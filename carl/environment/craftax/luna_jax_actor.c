/* The worker receives only the game's compact observation. The JAX world stays in Python. */
#include <stddef.h>
#include "full_policy.h"

static _Thread_local FPScratch scratch;

size_t luna_actor_bytes(void) { return sizeof(FPAgent); }

void luna_actor_reset(FPAgent *agent) {
    fp_reset(agent, UINT64_C(0xc4a6124f987a203d));
}

int luna_actor_goal(FPAgent *agent, const char *target, int directed) {
    FPCommand goal = {0};
    if (target && (!fp_parse_command(target, &goal, NULL, 0) || goal.stages != 1))
        return 0;
    fp_clear_command(agent);
    return !directed || fp_set_command(agent, &goal, NULL, 0);
}

int luna_actor_hit(const uint8_t *record, const char *target) {
    FPCommand goal;
    if (!fp_parse_command(target, &goal, NULL, 0) || goal.stages != 1)
        return 0;
    FPObservation observation;
    fp_decode_compact(&observation, record);
    for (int i = 0; i < goal.count; i++)
        if (!fp_goal_satisfied(&goal.goals[i], &observation))
            return 0;
    return 1;
}

static int ready(const FPObservation *obs) {
    static const int offsets[] = {0, -1, 1, -11, 11};
    int tile = obs->blocks[49 + offsets[obs->dir]];
    return obs->level == 8 && obs->boss_vulnerable && !obs->resting && !obs->sleeping
        && (tile == FP_BOSS || tile == FP_VULNERABLE);
}

int luna_actor_choose(FPAgent *agent, const uint8_t *record, float reward) {
    FPObservation obs;
    fp_decode_compact(&obs, record);
    FPConfig cfg = fp_default_config();
    if (!ready(&obs))
        return fp_act(agent, &obs, reward, &cfg, &scratch);
    FPAgent saved = *agent;
    int action = fp_act(agent, &obs, reward, &cfg, &scratch);
    if (action == FP_DO) {
        *agent = saved;
        return -1;
    }
    return action;
}

void luna_actor_commit(FPAgent *agent, const uint8_t *record, float reward, int action) {
    FPObservation obs;
    fp_decode_compact(&obs, record);
    if (action == FP_DO && ready(&obs)) {
        FPAgent saved = *agent;
        FPConfig cfg = fp_default_config();
        if (fp_act(agent, &obs, reward, &cfg, &scratch) == action)
            return;
        *agent = saved;
    }
    fp_observe_action(agent, &obs, reward, action, &scratch);
}
