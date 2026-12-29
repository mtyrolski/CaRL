/* Observation-only intent execution and primitive handoffs for the Luna player. */
#include "program_worker.c"

enum { LUNA_WORK, LUNA_ACT, LUNA_WAVE };
enum { LUNA_LIMIT, LUNA_HIT, LUNA_GUARD, LUNA_DEATH, LUNA_WIN, LUNA_STRIKE, LUNA_INTERRUPT };

typedef struct {
    int actions, reason;
    float min_health;
} LunaRoll;

static int facing_cell(const FPObservation *obs) {
    static const int offsets[] = {0, -1, 1, -11, 11};
    return 49 + offsets[obs->dir];
}

static bool can_strike(const FPObservation *obs) {
    int block = obs->blocks[facing_cell(obs)];
    return obs->level == 8 && obs->boss_vulnerable && !obs->sleeping && !obs->resting
        && (block == FP_BOSS || block == FP_VULNERABLE);
}

static int threats(const FPObservation *obs) {
    int n = 0;
    for (int i = 0; i < FP_VIEW; i++)
        n += obs->mobs[i][0] != 0 || obs->mobs[i][2] != 0 || obs->mobs[i][3] != 0;
    return n;
}

void luna_public_observation(const ProgramEpisode *episode, uint8_t *record) {
    craftax_encode_native_observation(&episode->world, record);
}

static int select_worker(ProgramEpisode *episode, const FPObservation *obs, const FPConfig *cfg) {
    if (!can_strike(obs))
        return fp_act(&episode->policy, obs, episode->previous_reward, cfg, &scratch);

    FPAgent saved = episode->policy;
    int action = fp_act(&episode->policy, obs, episode->previous_reward, cfg, &scratch);
    if (action == FP_DO) {
        episode->policy = saved;
        return -1;
    }
    return action;
}

static void observe_manual(ProgramEpisode *episode, const FPObservation *obs, const FPConfig *cfg, int action) {
    if (action == FP_DO && can_strike(obs)) {
        FPAgent saved = episode->policy;
        if (fp_act(&episode->policy, obs, episode->previous_reward, cfg, &scratch) == action)
            return;
        episode->policy = saved;
    }
    fp_observe_action(&episode->policy, obs, episode->previous_reward, action, &scratch);
}

/* Hit and guard checks use the native post-action boundary, including the last action in the budget. */
int luna_execute(ProgramEpisode *episode, int mode, int cap, const char *target, const uint8_t *manual,
                 float guard, uint8_t *tape, LunaRoll *roll) {
    FPCommand goal = {0};
    bool boss_hit = target && !strcmp(target, "boss:hit");
    bool has_goal = target && target[0] && !boss_hit;
    if (has_goal && (!fp_parse_command(target, &goal, NULL, 0) || goal.stages != 1))
        return 0;
    if ((mode == LUNA_WORK && !has_goal) || (boss_hit && mode != LUNA_ACT))
        return 0;
    if (mode == LUNA_ACT)
        for (int i = 0; i < cap; i++)
            if (manual[i] >= CRAFTAX_NUM_ACTIONS)
                return 0;

    FPObservation obs;
    observe(episode, &obs);
    fp_clear_command(&episode->policy);
    /* The requested next depth uses the worker's full expedition skills.
     * Exact equipment, supplies, recovery and returns use its directed compiler. */
    bool expedition = goal.count == 1 && goal.goals[0].kind == FP_GOAL_FLOOR
        && goal.goals[0].lo > obs.level;
    if (mode == LUNA_WORK && !expedition && !fp_set_command(&episode->policy, &goal, NULL, 0))
        return 0;
    FPConfig cfg = fp_default_config();
    int boss_start = episode->world.boss_progress;
    bool interrupted = false;
    *roll = (LunaRoll) {.min_health = obs.health};
    for (;;) {
        if (episode->world.achievements[CRAFTAX_ACH_DEFEAT_NECROMANCER])
            roll->reason = LUNA_WIN;
        else if (obs.health <= 0)
            roll->reason = LUNA_DEATH;
        else if (obs.health < guard)
            roll->reason = LUNA_GUARD;
        else if (reached(&goal, &obs) || (boss_hit && episode->world.boss_progress > boss_start))
            roll->reason = LUNA_HIT;
        else if (interrupted)
            roll->reason = LUNA_INTERRUPT;
        else if (roll->actions >= cap || done(episode))
            roll->reason = LUNA_LIMIT;
        else {
            int action;
            int count_before = 0;
            if (mode == LUNA_ACT) {
                action = manual[roll->actions];
                count_before = threats(&obs);
                observe_manual(episode, &obs, &cfg, action);
            } else {
                action = select_worker(episode, &obs, &cfg);
                if (action == -1) {
                    roll->reason = LUNA_STRIKE;
                    break;
                }
            }
            tape[roll->actions++] = (uint8_t)action;
            FPObservation previous = obs;
            int hits_before = episode->world.boss_progress;
            step(episode, action);
            observe(episode, &obs);
            if (obs.health < roll->min_health)
                roll->min_health = obs.health;
            if (mode == LUNA_ACT)
                interrupted = obs.health < previous.health || obs.level != previous.level
                    || threats(&obs) > count_before || obs.boss_vulnerable != previous.boss_vulnerable
                    || episode->world.boss_progress != hits_before;
            continue;
        }
        break;
    }
    fp_clear_command(&episode->policy);
    return 1;
}
