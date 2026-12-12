#ifndef COAST_LABEL_H
#define COAST_LABEL_H

#include <stddef.h>
#include <stdint.h>

/*
 * Native shoreline intersection engine.
 *
 * All coordinates are publication-paper coordinates in millimetres (mm),
 * stored as IEEE-754 double precision. Evaluations only perform exact-in-
 * double orientation / on-segment tests, so results are independent of the
 * on-screen zoom factor and are bitwise deterministic across threads and runs.
 *
 * Obstacle kinds:
 *   0 = land polygon (closed),   e.g. peninsula / mainland
 *   1 = reef polygon (closed),   isolated reef, carries a chart number
 *   2 = route corridor (closed), reserved shipping lane, print forbidden
 */

#define HB_KIND_LAND  0
#define HB_KIND_REEF  1
#define HB_KIND_ROUTE 2

typedef struct {
    double minx, miny, maxx, maxy;
} hb_box_t;

typedef struct {
    int32_t  obstacle_id;   /* index into the obstacle table, sorted by value */
    int32_t  kind;          /* HB_KIND_* of the blocker */
    int32_t  feature_no;    /* chart feature number (reef number, else -1)    */
    int32_t  edge_index;    /* edge index inside the blocking polygon         */
} hb_hit_t;

typedef struct {
    int32_t  char_index;
    int32_t  blocked;       /* 1 if a blocker exists, else 0                  */
    hb_hit_t hit;           /* valid only when blocked == 1                   */
} hb_char_result_t;

typedef struct {
    double    *coords;      /* interleaved x,y, 2*npoint doubles              */
    int32_t   *char_start;  /* char_count+1 offsets into coords               */
    hb_box_t  *char_boxes;  /* one bbox per character                         */
    int32_t    char_count;
    int32_t    npoint;
} hb_candidate_t;

typedef struct hb_engine hb_engine_t;

hb_engine_t *hb_engine_build(const double *coords, const int32_t *offsets,
                             const int32_t *kinds, const int32_t *feature_nos,
                             int32_t obstacle_count, double cell_size_mm);

void hb_engine_free(hb_engine_t *e);

/* Grid-accelerated evaluation, parallel over candidates (n_threads workers). */
int hb_eval_grid(hb_engine_t *e, const hb_candidate_t *cands, int32_t n_cand,
                 hb_char_result_t *out, int32_t n_threads);

/*
 * Reference evaluation: every character bbox is tested against every boundary
 * edge of every obstacle, with no spatial index, in a fixed order. Shared by
 * the benchmark comparison so both paths exercise identical predicates.
 */
int hb_eval_naive(hb_engine_t *e, const hb_candidate_t *cands,
                  int32_t n_cand, hb_char_result_t *out);

#endif
