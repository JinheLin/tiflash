// Copyright 2023 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <Common/Exception.h>
#include <Flash/Coprocessor/ColumnarScanContext.h>
#include <Flash/Coprocessor/ExecutionSummary.h>
#include <Flash/Statistics/BaseRuntimeStatistics.h>
#include <Storages/DeltaMerge/ScanContext.h>
#include <common/likely.h>

namespace DB
{
namespace
{
HashTableSizeKind toHashTableSizeKind(tipb::TiFlashHashTableSizeKind size_kind)
{
    switch (size_kind)
    {
    case tipb::TIFLASH_HASH_TABLE_SIZE_KIND_DISTINCT_KEY_COUNT:
        return HashTableSizeKind::DistinctKeyCount;
    case tipb::TIFLASH_HASH_TABLE_SIZE_KIND_BUILD_ROW_COUNT:
        return HashTableSizeKind::BuildRowCount;
    default:
        throw Exception("Unknown TiFlash hash table size kind", ErrorCodes::LOGICAL_ERROR);
    }
}

HashTableStats toHashTableStats(const tipb::TiFlashHashTableStats & stats)
{
    return {
        .size = stats.size(),
        .size_kind = toHashTableSizeKind(stats.size_kind()),
        .memory_bytes = stats.memory_bytes(),
    };
}

/// Merge local readers and remote tasks using the same counter semantics.
std::shared_ptr<const tipb::FTSExecutionSummary> mergeFTS(
    const std::shared_ptr<const tipb::FTSExecutionSummary> & current,
    const tipb::FTSExecutionSummary & other)
{
    if (!current)
        return std::make_shared<tipb::FTSExecutionSummary>(other);

    auto result = std::make_shared<tipb::FTSExecutionSummary>(*current);
    // Token count describes this query, not the number of shards. Once a task omits
    // it or disagrees, keep the count unknown even if a later task provides it.
    if (!other.has_query_token_count() || result->query_token_count() != other.query_token_count())
        result->clear_query_token_count();
    result->set_used_row_lookup(result->used_row_lookup() || other.used_row_lookup());
    result->set_index_query_time_sum_ns(result->index_query_time_sum_ns() + other.index_query_time_sum_ns());
    result->set_shard_count(result->shard_count() + other.shard_count());
    result->set_full_fallback_shard_count(result->full_fallback_shard_count() + other.full_fallback_shard_count());
    result->set_tantivy_index_count(result->tantivy_index_count() + other.tantivy_index_count());
    result->set_merge_mvcc_time_sum_ns(result->merge_mvcc_time_sum_ns() + other.merge_mvcc_time_sum_ns());
    result->set_merge_mvcc_output_count(result->merge_mvcc_output_count() + other.merge_mvcc_output_count());
    result->set_index_hit_count(result->index_hit_count() + other.index_hit_count());
    result->set_unindexed_read_count(result->unindexed_read_count() + other.unindexed_read_count());
    result->set_fallback_eval_count(result->fallback_eval_count() + other.fallback_eval_count());
    result->set_fallback_eval_time_sum_ns(result->fallback_eval_time_sum_ns() + other.fallback_eval_time_sum_ns());
    result->set_fallback_match_count(result->fallback_match_count() + other.fallback_match_count());
    result->set_fts_candidate_count(result->fts_candidate_count() + other.fts_candidate_count());
    result->set_row_lookup_time_sum_ns(result->row_lookup_time_sum_ns() + other.row_lookup_time_sum_ns());
    result->set_shard_query_time_sum_ns(result->shard_query_time_sum_ns() + other.shard_query_time_sum_ns());
    result->set_full_fallback_query_time_sum_ns(
        result->full_fallback_query_time_sum_ns() + other.full_fallback_query_time_sum_ns());
    result->set_unindexed_read_time_sum_ns(result->unindexed_read_time_sum_ns() + other.unindexed_read_time_sum_ns());
    result->set_row_lookup_count(result->row_lookup_count() + other.row_lookup_count());
    result->set_tantivy_segment_count(result->tantivy_segment_count() + other.tantivy_segment_count());
    result->set_expanded_term_count(result->expanded_term_count() + other.expanded_term_count());
    result->set_top_k_output_count(result->top_k_output_count() + other.top_k_output_count());
    result->set_tokenize_time_sum_ns(result->tokenize_time_sum_ns() + other.tokenize_time_sum_ns());
    result->set_bm25_stats_time_sum_ns(result->bm25_stats_time_sum_ns() + other.bm25_stats_time_sum_ns());
    result->set_score_time_sum_ns(result->score_time_sum_ns() + other.score_time_sum_ns());
    result->set_top_k_time_sum_ns(result->top_k_time_sum_ns() + other.top_k_time_sum_ns());
    result->set_tantivy_match_count(result->tantivy_match_count() + other.tantivy_match_count());
    result->set_index_source_visible_count(result->index_source_visible_count() + other.index_source_visible_count());
    result->set_index_cross_source_mvcc_input_count(
        result->index_cross_source_mvcc_input_count() + other.index_cross_source_mvcc_input_count());
    result->set_index_cross_source_mvcc_output_count(
        result->index_cross_source_mvcc_output_count() + other.index_cross_source_mvcc_output_count());
    result->set_index_cross_source_mvcc_time_sum_ns(
        result->index_cross_source_mvcc_time_sum_ns() + other.index_cross_source_mvcc_time_sum_ns());
    result->set_index_prepare_time_sum_ns(result->index_prepare_time_sum_ns() + other.index_prepare_time_sum_ns());
    result->set_fallback_score_time_sum_ns(result->fallback_score_time_sum_ns() + other.fallback_score_time_sum_ns());
    return result;
}
} // namespace

#if ENABLE_NEXT_GEN_COLUMNAR
void FTSExecutionContext::merge(const FTSRuntimeStats & reader)
{
    if (reader.shard_count == 0)
        return;

    tipb::FTSExecutionSummary other;
    other.set_index_query_time_sum_ns(reader.index_query_time_sum_ns);
    other.set_shard_count(reader.shard_count);
    other.set_full_fallback_shard_count(reader.full_fallback_shard_count);
    other.set_tantivy_index_count(reader.tantivy_index_count);
    other.set_merge_mvcc_time_sum_ns(reader.merge_mvcc_time_sum_ns);
    other.set_merge_mvcc_output_count(reader.merge_mvcc_output_count);
    other.set_index_hit_count(reader.index_hit_count);
    other.set_unindexed_read_count(reader.unindexed_read_count);
    other.set_fallback_eval_count(reader.fallback_eval_count);
    other.set_fallback_eval_time_sum_ns(reader.fallback_eval_time_sum_ns);
    other.set_fallback_match_count(reader.fallback_match_count);
    other.set_fts_candidate_count(reader.fts_candidate_count);
    other.set_row_lookup_time_sum_ns(reader.row_lookup_time_sum_ns);
    other.set_used_row_lookup(reader.used_row_lookup != 0);
    other.set_shard_query_time_sum_ns(reader.shard_query_time_sum_ns);
    other.set_full_fallback_query_time_sum_ns(reader.full_fallback_query_time_sum_ns);
    other.set_unindexed_read_time_sum_ns(reader.unindexed_read_time_sum_ns);
    other.set_query_token_count(reader.query_token_count);
    other.set_row_lookup_count(reader.row_lookup_count);
    other.set_tantivy_segment_count(reader.tantivy_segment_count);
    other.set_expanded_term_count(reader.expanded_term_count);
    other.set_top_k_output_count(reader.top_k_output_count);
    other.set_tokenize_time_sum_ns(reader.tokenize_time_sum_ns);
    other.set_bm25_stats_time_sum_ns(reader.bm25_stats_time_sum_ns);
    other.set_score_time_sum_ns(reader.score_time_sum_ns);
    other.set_top_k_time_sum_ns(reader.top_k_time_sum_ns);
    other.set_tantivy_match_count(reader.tantivy_match_count);
    other.set_index_source_visible_count(reader.index_source_visible_count);
    other.set_index_cross_source_mvcc_input_count(reader.index_cross_source_mvcc_input_count);
    other.set_index_cross_source_mvcc_output_count(reader.index_cross_source_mvcc_output_count);
    other.set_index_cross_source_mvcc_time_sum_ns(reader.index_cross_source_mvcc_time_sum_ns);
    other.set_index_prepare_time_sum_ns(reader.index_prepare_time_sum_ns);
    other.set_fallback_score_time_sum_ns(reader.fallback_score_time_sum_ns);

    std::lock_guard lock(mutex);
    summary = mergeFTS(summary, other);
}

std::shared_ptr<const tipb::FTSExecutionSummary> FTSExecutionContext::snapshot() const
{
    std::lock_guard lock(mutex);
    return summary;
}
#endif

ExecutionSummary::ExecutionSummary()
    : scan_context(std::make_shared<DM::ScanContext>())
{}

void ExecutionSummary::merge(const ExecutionSummary & other)
{
    if (time_processed_ns < other.time_processed_ns)
    {
        time_processed_ns = other.time_processed_ns;
        time_minTSO_wait_ns = other.time_minTSO_wait_ns;
        time_pipeline_breaker_wait_ns = other.time_pipeline_breaker_wait_ns;
        time_pipeline_queue_ns = other.time_pipeline_queue_ns;
    }

    num_produced_rows += other.num_produced_rows;
    num_iterations += other.num_iterations;
    concurrency += other.concurrency;
    inner_zone_send_bytes += other.inner_zone_send_bytes;
    inner_zone_receive_bytes += other.inner_zone_receive_bytes;
    inter_zone_send_bytes += other.inter_zone_send_bytes;
    inter_zone_receive_bytes += other.inter_zone_receive_bytes;
    if (other.hash_table_stats)
    {
        if (!hash_table_stats)
            hash_table_stats = other.hash_table_stats;
        else
            hash_table_stats->merge(*other.hash_table_stats);
    }
    if (other.joined_rows)
        joined_rows = joined_rows.value_or(0) + *other.joined_rows;
    if (other.fts)
        fts = mergeFTS(fts, *other.fts);
    ru_consumption = mergeRUConsumption(ru_consumption, other.ru_consumption);
    scan_context->merge(*other.scan_context);
    if (other.columnar_scan_context)
    {
        if (!columnar_scan_context)
            columnar_scan_context = std::make_shared<ColumnarScanContext>();
        columnar_scan_context->merge(*other.columnar_scan_context);
    }
}

void ExecutionSummary::merge(const tipb::ExecutorExecutionSummary & other)
{
    if (time_processed_ns < other.time_processed_ns())
    {
        time_processed_ns = other.time_processed_ns();
        time_minTSO_wait_ns = other.tiflash_wait_summary().mintso_wait_ns();
        time_pipeline_breaker_wait_ns = other.tiflash_wait_summary().pipeline_breaker_wait_ns();
        time_pipeline_queue_ns = other.tiflash_wait_summary().pipeline_queue_wait_ns();
    }
    num_produced_rows += other.num_produced_rows();
    num_iterations += other.num_iterations();
    concurrency += other.concurrency();
    inner_zone_send_bytes += other.tiflash_network_summary().inner_zone_send_bytes();
    inner_zone_receive_bytes += other.tiflash_network_summary().inner_zone_receive_bytes();
    inter_zone_send_bytes += other.tiflash_network_summary().inter_zone_send_bytes();
    inter_zone_receive_bytes += other.tiflash_network_summary().inter_zone_receive_bytes();
    if (other.has_tiflash_hash_table_stats())
    {
        const auto other_hash_table_stats = toHashTableStats(other.tiflash_hash_table_stats());
        if (!hash_table_stats)
            hash_table_stats = other_hash_table_stats;
        else
            hash_table_stats->merge(other_hash_table_stats);
    }
    if (other.has_tiflash_join_stats() && other.tiflash_join_stats().has_joined_rows())
        joined_rows = joined_rows.value_or(0) + other.tiflash_join_stats().joined_rows();
    if (other.has_fts())
        fts = mergeFTS(fts, other.fts());
    ru_consumption = mergeRUConsumption(ru_consumption, parseRUConsumption(other));
    if (other.has_tiflash_scan_context())
        scan_context->merge(other.tiflash_scan_context());
    if (other.has_columnar_scan_context())
    {
        if (!columnar_scan_context)
            columnar_scan_context = std::make_shared<ColumnarScanContext>();
        columnar_scan_context->merge(other.columnar_scan_context());
    }
}

void ExecutionSummary::fill(const BaseRuntimeStatistics & other)
{
    time_processed_ns = other.execution_time_ns;
    time_minTSO_wait_ns = other.minTSO_wait_time_ns;
    time_pipeline_breaker_wait_ns = other.pipeline_breaker_wait_time_ns;
    time_pipeline_queue_ns = other.queue_wait_time_ns;
    num_produced_rows = other.rows;
    num_iterations = other.blocks;
    concurrency = other.concurrency;
    inner_zone_send_bytes = other.inner_zone_send_bytes;
    inner_zone_receive_bytes = other.inner_zone_receive_bytes;
    inter_zone_send_bytes = other.inter_zone_send_bytes;
    inter_zone_receive_bytes = other.inter_zone_receive_bytes;
}

void ExecutionSummary::init(const tipb::ExecutorExecutionSummary & other)
{
    time_processed_ns = other.time_processed_ns();
    time_minTSO_wait_ns = other.tiflash_wait_summary().mintso_wait_ns();
    time_pipeline_breaker_wait_ns = other.tiflash_wait_summary().pipeline_breaker_wait_ns();
    time_pipeline_queue_ns = other.tiflash_wait_summary().pipeline_queue_wait_ns();
    num_produced_rows = other.num_produced_rows();
    num_iterations = other.num_iterations();
    concurrency = other.concurrency();
    inner_zone_send_bytes = other.tiflash_network_summary().inner_zone_send_bytes();
    inner_zone_receive_bytes = other.tiflash_network_summary().inner_zone_receive_bytes();
    inter_zone_send_bytes = other.tiflash_network_summary().inter_zone_send_bytes();
    inter_zone_receive_bytes = other.tiflash_network_summary().inter_zone_receive_bytes();
    if (other.has_tiflash_hash_table_stats())
        hash_table_stats = toHashTableStats(other.tiflash_hash_table_stats());
    if (other.has_tiflash_join_stats() && other.tiflash_join_stats().has_joined_rows())
        joined_rows = other.tiflash_join_stats().joined_rows();
    fts = other.has_fts() ? std::make_shared<tipb::FTSExecutionSummary>(other.fts()) : nullptr;
    ru_consumption = parseRUConsumption(other);
    if (other.has_tiflash_scan_context())
        scan_context->deserialize(other.tiflash_scan_context());
    if (other.has_columnar_scan_context())
    {
        columnar_scan_context = std::make_shared<ColumnarScanContext>();
        columnar_scan_context->deserialize(other.columnar_scan_context());
    }
}

resource_manager::Consumption parseRUConsumption(const tipb::ExecutorExecutionSummary & pb)
{
    resource_manager::Consumption ru_consumption;
    if (pb.has_ru_consumption())
    {
        RUNTIME_CHECK_MSG(
            ru_consumption.ParseFromString(pb.ru_consumption()),
            "failed to parse ru consumption from execution summary");
    }
    return ru_consumption;
}

resource_manager::Consumption mergeRUConsumption(
    const resource_manager::Consumption & left,
    const resource_manager::Consumption & right)
{
    // TiFlash only support read related RU for now.
    // So ignore merge other fields.
    resource_manager::Consumption sum;
    sum.set_r_r_u(left.r_r_u() + right.r_r_u());
    sum.set_read_bytes(left.read_bytes() + right.read_bytes());
    sum.set_total_cpu_time_ms(left.total_cpu_time_ms() + right.total_cpu_time_ms());
    return sum;
}
} // namespace DB
