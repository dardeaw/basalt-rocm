#include "hip/hip_runtime.h"
// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) hipStreamSynchronize(cs_);
    if (cs2_) hipStreamSynchronize(cs2_);
    if (cs3_) hipStreamSynchronize(cs3_);
    if (ev_done_) hipEventDestroy(ev_done_);
    for (auto& e : prefill_dev_exec_) if (e) hipGraphExecDestroy(e);
    if (pf_dev_) hipFree(pf_dev_);
    if (view_pages_ > 0 && view_count_[0] + view_count_[1] + view_count_[2] + view_count_[3] > 0)
        basalt::log::info("basalt mtp", "slot drafts with the store in place: %llu; through the working K/V: %llu held "
                          "there, %llu with cells the store lacks, %llu past its backed pages",
                          (unsigned long long) view_count_[0], (unsigned long long) view_count_[1],
                          (unsigned long long) view_count_[2], (unsigned long long) view_count_[3]);
    if (pass_count_[0] + pass_count_[2] + pass_count_[3] + pass_count_[4] + pass_count_[5] > 0)
        basalt::log::info("basalt mtp", "slot drafts in one pass: %llu rounds, %llu drafts; chain passes of 2 slots %llu, "
                          "3-4 %llu, 5-8 %llu, 9+ %llu; chains on the step graphs %llu; rounds slot by slot: %llu the "
                          "layer's paths, %llu a slot not in place, %llu a chain the passes do not take, %llu more "
                          "slots than a pass takes; %.1f ms of checked rounds put back; rounds where a slot's host took "
                          "fewer drafts than its device made %llu (%llu drafts not taken)",
                          (unsigned long long) pass_count_[0], (unsigned long long) pass_count_[1],
                          (unsigned long long) chain_count_[0], (unsigned long long) chain_count_[1],
                          (unsigned long long) chain_count_[2], (unsigned long long) chain_count_[3],
                          (unsigned long long) chain_count_[4], (unsigned long long) pass_count_[2],
                          (unsigned long long) pass_count_[3], (unsigned long long) pass_count_[4],
                          (unsigned long long) pass_count_[5], ms_put_back_, (unsigned long long) pass_host_[0],
                          (unsigned long long) pass_host_[1]);
#ifdef BASALT_MTP_SLOT_CHECKS
    if (check_count_[0] > 0) slot_check_line();
    if (check_mode_ == 6 && !dead_)   // the planted failure ends the drafter: a run it never reached tested nothing
        basalt::log::error("basalt mtp", "slot pass check: fault 6 was never planted; the failure path is untested");
#endif
    if (pass_arena_) hipFree(pass_arena_);
    for (KvArena* a : store_arena_) delete a;   // the stores in place before the ranges they borrow
    delete view_work_;
    delete view_ranges_;
    if (view_tabs_) hipFree(view_tabs_);
    if (view_live_) hipFree(view_live_);
    if (rstage_) hipFree(rstage_);
    if (rkeep_) hipFree(rkeep_);
    if (own_R_) hipFree(own_R_);
    if (relay_) hipFree(relay_);
    for (float* r : pend_R_) if (r) hipFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    if (cs_) hipStreamDestroy(cs_);
    if (cs2_) hipStreamDestroy(cs2_);
    if (cs3_) hipStreamDestroy(cs3_);
    if (ev_pf_) hipEventDestroy(ev_pf_);
    if (ev_pfj_) hipEventDestroy(ev_pfj_);
    if (ev_fork_) hipEventDestroy(ev_fork_);
    if (ev_join_) hipEventDestroy(ev_join_);
    if (dense_) hipFree(dense_);
    if (experts_) hipFree(experts_);
    qsa_state_release(st_);
    if (state_arena_) hipFree(state_arena_);
    if (arena_) hipFree(arena_);
    if (head_logits_) hipFree(head_logits_);
    if (dhead_) hipFree(dhead_);
    if (q4_) hipFree(q4_);
    if (screen_) hipFree(screen_);
    if (screen_scr_) hipFree(screen_scr_);
    if (dvocab_) hipFree(dvocab_);
    if (dxids_) hipFree(dxids_);
    if (top_scratch_) hipFree(top_scratch_);
    if (proxy_) hipFree(proxy_);
    if (proxy_scratch_) hipFree(proxy_scratch_);
    if (gstamp_) hipFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, diag_, h_pout_};
    for (void* h : hosts) if (h) hipHostFree(h);
}


}
