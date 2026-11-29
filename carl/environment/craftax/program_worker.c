/* Bridge to the pinned Craftax Full C engine and Gallego's public-observation worker. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#define CRAFTAX_CORE_ONLY
#define CRAFTAX_COMPACT_OBS
#include "craftax_full.c"
#include "full_policy.h"

typedef struct {
    CraftaxState world;
    FPAgent policy;
    CraftaxThreefryKey key;
    float previous_reward;
    double total_reward;
    int deepest;
} ProgramEpisode;

typedef struct {
    int tick, floor, deepest, won, done, ladder_open, down_known;
    int food, drink, energy, mana, strength, dexterity, experience;
    int inventory[FP_INVENTORY], armour[4], spells[2];
    int hits, achievements;
    float health;
    double score;
} ProgramStatus;

typedef struct {
    int actions, hit, preserved;
    float min_health;
} ProgramRoll;

static _Thread_local FPScratch scratch;

static uint64_t seed_mix(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void observe(const ProgramEpisode *episode, FPObservation *obs) {
    uint8_t record[996];
    craftax_encode_native_observation(&episode->world, record);
    fp_decode_compact(obs, record);
}

static bool done(const ProgramEpisode *episode) {
    return episode->world.achievements[49] || craftax_is_game_over_native(&episode->world);
}

static void step(ProgramEpisode *episode, int action) {
    CraftaxThreefryKey step_key, step_rng, discard;
    craftax_threefry_split(episode->key, &episode->key, &step_key);
    craftax_threefry_split(step_key, &step_rng, &discard);
    episode->previous_reward = craftax_gameplay_step_native(&episode->world, action, step_rng);
    episode->total_reward += episode->previous_reward;
    if (episode->world.player_level > episode->deepest)
        episode->deepest = episode->world.player_level;
}

size_t program_episode_bytes(void) { return sizeof(ProgramEpisode); }
size_t program_world_bytes(void) { return sizeof(CraftaxState); }

void program_init(void) {
    craftax_set_lazy_floors(1);
    craftax_wg_init_cell_templates();
}

void program_reset(ProgramEpisode *episode, uint32_t seed) {
    memset(episode, 0, sizeof(*episode));
    Craftax env = {0};
    env.state = &episode->world;
    env.seed = seed;
    craftax_reset_state_from_seed(&env);
    episode->key = env.rng_key;
    fp_reset(&episode->policy, seed_mix(seed));
}

void program_fork(ProgramEpisode *episode, uint32_t salt) {
    episode->key = craftax_threefry_fold_in(episode->key, salt);
}

void program_status(const ProgramEpisode *episode, ProgramStatus *status) {
    FPObservation obs;
    observe(episode, &obs);
    *status = (ProgramStatus) {
        .tick = episode->world.timestep, .floor = obs.level, .deepest = episode->deepest,
        .won = episode->world.achievements[49], .done = done(episode),
        .ladder_open = obs.clear, .down_known = episode->policy.floors[obs.level].down >= 0,
        .food = obs.food, .drink = obs.drink, .energy = obs.energy, .mana = obs.mana,
        .strength = obs.str, .dexterity = obs.dex, .experience = obs.xp,
        .health = obs.health, .hits = episode->world.boss_progress, .score = episode->total_reward,
    };
    memcpy(status->inventory, obs.inv, sizeof(status->inventory));
    memcpy(status->armour, obs.armour, sizeof(status->armour));
    memcpy(status->spells, obs.spells, sizeof(status->spells));
    for (int i = 0; i < CRAFTAX_NUM_ACHIEVEMENTS; i++)
        status->achievements += episode->world.achievements[i];
}

/* This bridge uses a conjunction of single-stage native goal atoms. */
static bool reached(const FPCommand *goal, const FPObservation *obs) {
    if (goal->count == 0)
        return false;
    for (int i = 0; i < goal->count; i++)
        if (!fp_goal_satisfied(&goal->goals[i], obs))
            return false;
    return true;
}

int program_roll(ProgramEpisode *episode, int cap, const char *target, int deliberate,
                 float preserve_health, uint8_t *tape, ProgramRoll *roll) {
    FPCommand goal = {0};
    if (target && (!fp_parse_command(target, &goal, NULL, 0) || goal.stages != 1))
        return 0;
    fp_clear_command(&episode->policy);
    if (deliberate && (!target || !fp_set_command(&episode->policy, &goal, NULL, 0)))
        return 0;
    FPConfig cfg = fp_default_config();
    FPObservation obs;
    observe(episode, &obs);
    *roll = (ProgramRoll) {.min_health = obs.health, .preserved = obs.health >= preserve_health};
    while (roll->actions < cap && roll->preserved && !done(episode) && !reached(&goal, &obs)) {
        int action = fp_act(&episode->policy, &obs, episode->previous_reward, &cfg, &scratch);
        if (tape)
            tape[roll->actions] = (uint8_t)action;
        step(episode, action);
        roll->actions++;
        observe(episode, &obs);
        if (obs.health < roll->min_health)
            roll->min_health = obs.health;
        if (obs.health < preserve_health || obs.health <= 0)
            roll->preserved = 0;
    }
    roll->hit = roll->preserved && reached(&goal, &obs);
    fp_clear_command(&episode->policy);
    return 1;
}

int program_apply(ProgramEpisode *episode, const uint8_t *tape, int count) {
    for (int i = 0; i < count; i++) {
        if (tape[i] >= 43 || done(episode))
            return i;
        step(episode, tape[i]);
    }
    return count;
}
