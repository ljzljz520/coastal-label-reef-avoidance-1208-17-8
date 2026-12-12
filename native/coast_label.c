#include "coast_label.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define HB_MAX_GRID_DIM 4096

typedef struct {
    int32_t obstacle_id;
    int32_t edge_index;
    double ax, ay, bx, by;
} hb_grid_edge_t;

typedef struct {
    int32_t kind;
    int32_t feature_no;
    int32_t npts;
    double *pts;        /* 2*npts */
    hb_box_t box;
} hb_obstacle_t;

struct hb_engine {
    int32_t n_obs;
    hb_obstacle_t *obs;

    int32_t nx, ny;
    double cell;
    double ox, oy;
    size_t *cell_start;       /* (nx*ny + 1) offsets into grid_edges      */
    hb_grid_edge_t *edges;
    size_t *id_start;         /* (nx*ny + 1) offsets into cell_obs_ids    */
    int32_t *cell_obs_ids;    /* obstacle ids whose bbox covers the cell  */
};

/* ------------------------------- predicates ------------------------------ */

static double orient(double ax, double ay, double bx, double by,
                     double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static int on_segment(double ax, double ay, double bx, double by,
                      double px, double py) {
    if (orient(ax, ay, bx, by, px, py) != 0.0) return 0;
    return px >= fmin(ax, bx) && px <= fmax(ax, bx) &&
           py >= fmin(ay, by) && py <= fmax(ay, by);
}

static int segments_cross(double ax, double ay, double bx, double by,
                          double cx, double cy, double dx, double dy) {
    double o1 = orient(ax, ay, bx, by, cx, cy);
    double o2 = orient(ax, ay, bx, by, dx, dy);
    double o3 = orient(cx, cy, dx, dy, ax, ay);
    double o4 = orient(cx, cy, dx, dy, bx, by);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)))
        return 1;
    if (o1 == 0.0 && on_segment(ax, ay, bx, by, cx, cy)) return 1;
    if (o2 == 0.0 && on_segment(ax, ay, bx, by, dx, dy)) return 1;
    if (o3 == 0.0 && on_segment(cx, cy, dx, dy, ax, ay)) return 1;
    if (o4 == 0.0 && on_segment(cx, cy, dx, dy, bx, by)) return 1;
    return 0;
}

static int point_in_box(double px, double py, const hb_box_t *b) {
    return px >= b->minx && px <= b->maxx &&
           py >= b->miny && py <= b->maxy;
}

static int segment_vs_box(double ax, double ay, double bx, double by,
                          const hb_box_t *b) {
    if (fmax(ax, bx) < b->minx || fmin(ax, bx) > b->maxx ||
        fmax(ay, by) < b->miny || fmin(ay, by) > b->maxy)
        return 0;
    if (point_in_box(ax, ay, b) || point_in_box(bx, by, b)) return 1;
    double x0 = b->minx, x1 = b->maxx, y0 = b->miny, y1 = b->maxy;
    if (segments_cross(ax, ay, bx, by, x0, y0, x1, y0)) return 1;
    if (segments_cross(ax, ay, bx, by, x1, y0, x1, y1)) return 1;
    if (segments_cross(ax, ay, bx, by, x1, y1, x0, y1)) return 1;
    if (segments_cross(ax, ay, bx, by, x0, y1, x0, y0)) return 1;
    return 0;
}

static int point_in_polygon(double px, double py, const hb_obstacle_t *o) {
    int inside = 0;
    int n = o->npts;
    const double *p = o->pts;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = p[2 * i], yi = p[2 * i + 1];
        double xj = p[2 * j], yj = p[2 * j + 1];
        if ((yi > py) != (yj > py)) {
            double x = xj + (xi - xj) * (py - yj) / (yi - yj);
            if (x > px) inside = !inside;
        }
    }
    return inside;
}

/* --------------------------------- build --------------------------------- */

static void box_of(const double *pts, int npts, hb_box_t *out) {
    out->minx = out->maxx = pts[0];
    out->miny = out->maxy = pts[1];
    for (int i = 1; i < npts; ++i) {
        double x = pts[2 * i], y = pts[2 * i + 1];
        if (x < out->minx) out->minx = x;
        if (x > out->maxx) out->maxx = x;
        if (y < out->miny) out->miny = y;
        if (y > out->maxy) out->maxy = y;
    }
}

hb_engine_t *hb_engine_build(const double *coords, const int32_t *offsets,
                             const int32_t *kinds, const int32_t *feature_nos,
                             int32_t obstacle_count, double cell_size_mm) {
    if (!coords || !offsets || obstacle_count <= 0) return NULL;
    hb_engine_t *e = (hb_engine_t *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->n_obs = obstacle_count;
    e->obs = (hb_obstacle_t *)calloc((size_t)obstacle_count, sizeof(*e->obs));
    if (!e->obs) goto fail;

    hb_box_t world = {0};
    for (int32_t o = 0; o < obstacle_count; ++o) {
        int32_t start = offsets[o], end = offsets[o + 1];
        int32_t n = end - start;
        if (n < 3) goto fail;
        hb_obstacle_t *ob = &e->obs[o];
        ob->kind = kinds[o];
        ob->feature_no = feature_nos ? feature_nos[o] : -1;
        ob->npts = n;
        ob->pts = (double *)malloc((size_t)(2 * n) * sizeof(double));
        if (!ob->pts) goto fail;
        memcpy(ob->pts, coords + 2 * start, (size_t)(2 * n) * sizeof(double));
        box_of(ob->pts, n, &ob->box);
        if (o == 0) world = ob->box;
        else {
            if (ob->box.minx < world.minx) world.minx = ob->box.minx;
            if (ob->box.miny < world.miny) world.miny = ob->box.miny;
            if (ob->box.maxx > world.maxx) world.maxx = ob->box.maxx;
            if (ob->box.maxy > world.maxy) world.maxy = ob->box.maxy;
        }
    }

    double cell = cell_size_mm > 0.0 ? cell_size_mm : 5.0;
    double w = fmax(world.maxx - world.minx, 1e-9);
    double h = fmax(world.maxy - world.miny, 1e-9);
    int32_t nx = (int32_t)floor(w / cell) + 1;
    int32_t ny = (int32_t)floor(h / cell) + 1;
    if (nx > HB_MAX_GRID_DIM) {
        nx = HB_MAX_GRID_DIM;
        cell = fmax(cell, w / nx);
    }
    if (ny > HB_MAX_GRID_DIM) {
        ny = HB_MAX_GRID_DIM;
        cell = fmax(cell, h / ny);
    }
    e->nx = nx; e->ny = ny; e->cell = cell;
    e->ox = world.minx; e->oy = world.miny;
    size_t ncells = (size_t)nx * (size_t)ny;

    size_t *edge_count = (size_t *)calloc(ncells, sizeof(size_t));
    size_t *id_count = (size_t *)calloc(ncells, sizeof(size_t));
    if (!edge_count || !id_count) { free(edge_count); free(id_count); goto fail; }

    /* two-pass fill: count entries per cell first */
    for (int32_t o = 0; o < obstacle_count; ++o) {
        const hb_obstacle_t *ob = &e->obs[o];
        int32_t cx0 = (int32_t)floor((ob->box.minx - e->ox) / cell);
        int32_t cy0 = (int32_t)floor((ob->box.miny - e->oy) / cell);
        int32_t cx1 = (int32_t)floor((ob->box.maxx - e->ox) / cell);
        int32_t cy1 = (int32_t)floor((ob->box.maxy - e->oy) / cell);
        if (cx0 < 0) cx0 = 0;
        if (cy0 < 0) cy0 = 0;
        if (cx1 >= nx) cx1 = nx - 1;
        if (cy1 >= ny) cy1 = ny - 1;
        for (int32_t cy = cy0; cy <= cy1; ++cy)
            for (int32_t cx = cx0; cx <= cx1; ++cx)
                ++id_count[(size_t)cy * nx + cx];

        int n = ob->npts;
        for (int k = 0; k < n; ++k) {
            int k2 = (k + 1) % n;
            double ax = ob->pts[2 * k], ay = ob->pts[2 * k + 1];
            double bx = ob->pts[2 * k2], by = ob->pts[2 * k2 + 1];
            int32_t ex0 = (int32_t)floor((fmin(ax, bx) - e->ox) / cell);
            int32_t ey0 = (int32_t)floor((fmin(ay, by) - e->oy) / cell);
            int32_t ex1 = (int32_t)floor((fmax(ax, bx) - e->ox) / cell);
            int32_t ey1 = (int32_t)floor((fmax(ay, by) - e->oy) / cell);
            if (ex0 < 0) ex0 = 0;
            if (ey0 < 0) ey0 = 0;
            if (ex1 >= nx) ex1 = nx - 1;
            if (ey1 >= ny) ey1 = ny - 1;
            for (int32_t cy = ey0; cy <= ey1; ++cy)
                for (int32_t cx = ex0; cx <= ex1; ++cx)
                    ++edge_count[(size_t)cy * nx + cx];
        }
    }

    e->cell_start = (size_t *)malloc((ncells + 1) * sizeof(size_t));
    e->id_start = (size_t *)malloc((ncells + 1) * sizeof(size_t));
    if (!e->cell_start || !e->id_start) { free(edge_count); free(id_count); goto fail; }
    e->cell_start[0] = 0;
    e->id_start[0] = 0;
    for (size_t c = 0; c < ncells; ++c) {
        e->cell_start[c + 1] = e->cell_start[c] + edge_count[c];
        e->id_start[c + 1] = e->id_start[c] + id_count[c];
    }
    e->edges = (hb_grid_edge_t *)malloc(e->cell_start[ncells] * sizeof(hb_grid_edge_t));
    e->cell_obs_ids = (int32_t *)malloc(e->id_start[ncells] * sizeof(int32_t));
    if ((e->cell_start[ncells] && !e->edges) ||
        (e->id_start[ncells] && !e->cell_obs_ids)) {
        free(edge_count); free(id_count); goto fail;
    }
    memset(edge_count, 0, ncells * sizeof(size_t));
    memset(id_count, 0, ncells * sizeof(size_t));

    for (int32_t o = 0; o < obstacle_count; ++o) {
        const hb_obstacle_t *ob = &e->obs[o];
        int32_t cx0 = (int32_t)floor((ob->box.minx - e->ox) / cell);
        int32_t cy0 = (int32_t)floor((ob->box.miny - e->oy) / cell);
        int32_t cx1 = (int32_t)floor((ob->box.maxx - e->ox) / cell);
        int32_t cy1 = (int32_t)floor((ob->box.maxy - e->oy) / cell);
        if (cx0 < 0) cx0 = 0;
        if (cy0 < 0) cy0 = 0;
        if (cx1 >= nx) cx1 = nx - 1;
        if (cy1 >= ny) cy1 = ny - 1;
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                size_t c = (size_t)cy * nx + cx;
                e->cell_obs_ids[e->id_start[c] + id_count[c]++] = o;
            }
        }
        int n = ob->npts;
        for (int k = 0; k < n; ++k) {
            int k2 = (k + 1) % n;
            double ax = ob->pts[2 * k], ay = ob->pts[2 * k + 1];
            double bx = ob->pts[2 * k2], by = ob->pts[2 * k2 + 1];
            int32_t ex0 = (int32_t)floor((fmin(ax, bx) - e->ox) / cell);
            int32_t ey0 = (int32_t)floor((fmin(ay, by) - e->oy) / cell);
            int32_t ex1 = (int32_t)floor((fmax(ax, bx) - e->ox) / cell);
            int32_t ey1 = (int32_t)floor((fmax(ay, by) - e->oy) / cell);
            if (ex0 < 0) ex0 = 0;
            if (ey0 < 0) ey0 = 0;
            if (ex1 >= nx) ex1 = nx - 1;
            if (ey1 >= ny) ey1 = ny - 1;
            hb_grid_edge_t ge = {o, k, ax, ay, bx, by};
            for (int32_t cy = ey0; cy <= ey1; ++cy)
                for (int32_t cx = ex0; cx <= ex1; ++cx) {
                    size_t c = (size_t)cy * nx + cx;
                    e->edges[e->cell_start[c] + edge_count[c]++] = ge;
                }
        }
    }
    free(edge_count);
    free(id_count);
    return e;

fail:
    if (e) {
        if (e->obs) {
            for (int32_t i = 0; i < e->n_obs; ++i) free(e->obs[i].pts);
            free(e->obs);
        }
        free(e->cell_start); free(e->id_start);
        free(e->edges); free(e->cell_obs_ids);
        free(e);
    }
    return NULL;
}

void hb_engine_free(hb_engine_t *e) {
    if (!e) return;
    for (int32_t i = 0; i < e->n_obs; ++i) free(e->obs[i].pts);
    free(e->obs);
    free(e->cell_start);
    free(e->id_start);
    free(e->edges);
    free(e->cell_obs_ids);
    free(e);
}

/* ------------------------------- evaluation ------------------------------ */

static int better_hit(const hb_hit_t *best, int oid, int edge) {
    if (best->obstacle_id < 0) return 1;
    if (oid != best->obstacle_id) return oid < best->obstacle_id;
    return edge < best->edge_index;
}

static int box_blocked_naive(hb_engine_t *e, const hb_box_t *b,
                             double center_x, double center_y,
                             hb_hit_t *hit) {
    *hit = (hb_hit_t){-1, -1, -1, -1};
    /* phase 1: boundary edges, smallest (obstacle, edge) wins */
    for (int32_t o = 0; o < e->n_obs; ++o) {
        const hb_obstacle_t *ob = &e->obs[o];
        if (b->maxx < ob->box.minx || b->minx > ob->box.maxx ||
            b->maxy < ob->box.miny || b->miny > ob->box.maxy)
            continue;
        for (int k = 0; k < ob->npts; ++k) {
            int k2 = (k + 1) % ob->npts;
            if (segment_vs_box(ob->pts[2 * k], ob->pts[2 * k + 1],
                               ob->pts[2 * k2], ob->pts[2 * k2 + 1], b) &&
                better_hit(hit, o, k)) {
                hit->obstacle_id = o;
                hit->edge_index = k;
            }
        }
    }
    if (hit->obstacle_id >= 0) return 1;

    /* phase 2: glyph fully encloses a polygon -> center containment */
    for (int32_t o = 0; o < e->n_obs; ++o) {
        const hb_obstacle_t *ob = &e->obs[o];
        if (!point_in_box(center_x, center_y, &ob->box)) continue;
        if (point_in_polygon(center_x, center_y, ob)) {
            hit->obstacle_id = o;
            hit->edge_index = -1;
            return 1;
        }
    }
    return 0;
}

static int box_blocked_grid(hb_engine_t *e, const hb_box_t *b,
                            double center_x, double center_y,
                            hb_hit_t *hit) {
    *hit = (hb_hit_t){-1, -1, -1, -1};
    int32_t cx0 = (int32_t)floor((b->minx - e->ox) / e->cell);
    int32_t cy0 = (int32_t)floor((b->miny - e->oy) / e->cell);
    int32_t cx1 = (int32_t)floor((b->maxx - e->ox) / e->cell);
    int32_t cy1 = (int32_t)floor((b->maxy - e->oy) / e->cell);
    if (cx0 < 0) cx0 = 0;
        if (cy0 < 0) cy0 = 0;
    if (cx1 >= e->nx) cx1 = e->nx - 1;
    if (cy1 >= e->ny) cy1 = e->ny - 1;

    for (int32_t cy = cy0; cy <= cy1; ++cy) {
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            size_t c = (size_t)cy * e->nx + cx;
            for (size_t i = e->cell_start[c]; i < e->cell_start[c + 1]; ++i) {
                const hb_grid_edge_t *ge = &e->edges[i];
                if (segment_vs_box(ge->ax, ge->ay, ge->bx, ge->by, b) &&
                    better_hit(hit, ge->obstacle_id, ge->edge_index)) {
                    hit->obstacle_id = ge->obstacle_id;
                    hit->edge_index = ge->edge_index;
                }
            }
        }
    }
    if (hit->obstacle_id >= 0) return 1;

    int32_t pcx = (int32_t)floor((center_x - e->ox) / e->cell);
    int32_t pcy = (int32_t)floor((center_y - e->oy) / e->cell);
    if (pcx >= 0 && pcy >= 0 && pcx < e->nx && pcy < e->ny) {
        size_t c = (size_t)pcy * e->nx + pcx;
        int32_t best_obs = INT32_MAX;
        for (size_t i = e->id_start[c]; i < e->id_start[c + 1]; ++i) {
            int32_t o = e->cell_obs_ids[i];
            const hb_obstacle_t *ob = &e->obs[o];
            if (point_in_box(center_x, center_y, &ob->box) &&
                point_in_polygon(center_x, center_y, ob) && o < best_obs)
                best_obs = o;
        }
        if (best_obs != INT32_MAX) {
            hit->obstacle_id = best_obs;
            hit->edge_index = -1;
            return 1;
        }
    }
    return 0;
}

static void fill_hit(hb_engine_t *e, hb_char_result_t *r, const hb_hit_t *hit) {
    const hb_obstacle_t *ob = &e->obs[hit->obstacle_id];
    r->blocked = 1;
    r->hit.obstacle_id = hit->obstacle_id;
    r->hit.kind = ob->kind;
    r->hit.feature_no = ob->feature_no;
    r->hit.edge_index = hit->edge_index;
}

int hb_eval_naive(hb_engine_t *e, const hb_candidate_t *cands,
                  int32_t n_cand, hb_char_result_t *out) {
    if (!e || !cands || !out || n_cand < 0) return -1;
    for (int32_t ci = 0; ci < n_cand; ++ci) {
        const hb_candidate_t *c = &cands[ci];
        for (int32_t ch = 0; ch < c->char_count; ++ch) {
            hb_char_result_t *r = &out[(int64_t)ci * c->char_count + ch];
            r->char_index = ch;
            r->blocked = 0;
            r->hit.obstacle_id = -1;
            r->hit.kind = -1;
            r->hit.feature_no = -1;
            r->hit.edge_index = -1;
            hb_hit_t hit;
            const hb_box_t *b = &c->char_boxes[ch];
            double cx = (b->minx + b->maxx) * 0.5;
            double cy = (b->miny + b->maxy) * 0.5;
            if (box_blocked_naive(e, b, cx, cy, &hit)) fill_hit(e, r, &hit);
        }
    }
    return 0;
}

typedef struct {
    hb_engine_t *engine;
    const hb_candidate_t *cands;
    int32_t n_cand;
    hb_char_result_t *out;
    atomic_int next;
} hb_worker_arg_t;

static void *grid_worker(void *raw) {
    hb_worker_arg_t *a = (hb_worker_arg_t *)raw;
    int32_t ci;
    while ((ci = atomic_fetch_add(&a->next, 1)) < a->n_cand) {
        const hb_candidate_t *c = &a->cands[ci];
        for (int32_t ch = 0; ch < c->char_count; ++ch) {
            hb_char_result_t *r = &a->out[(int64_t)ci * c->char_count + ch];
            r->char_index = ch;
            r->blocked = 0;
            r->hit.obstacle_id = -1;
            r->hit.kind = -1;
            r->hit.feature_no = -1;
            r->hit.edge_index = -1;
            hb_hit_t hit;
            const hb_box_t *b = &c->char_boxes[ch];
            double cx = (b->minx + b->maxx) * 0.5;
            double cy = (b->miny + b->maxy) * 0.5;
            if (box_blocked_grid(a->engine, b, cx, cy, &hit))
                fill_hit(a->engine, r, &hit);
        }
    }
    return NULL;
}

int hb_eval_grid(hb_engine_t *e, const hb_candidate_t *cands, int32_t n_cand,
                 hb_char_result_t *out, int32_t n_threads) {
    if (!e || !cands || !out || n_cand < 0) return -1;
    if (n_threads <= 1) {
        hb_worker_arg_t a = {e, cands, n_cand, out, 0};
        grid_worker(&a);
        return 0;
    }
    int32_t cap = n_threads > 64 ? 64 : n_threads;
    pthread_t *threads = (pthread_t *)malloc((size_t)cap * sizeof(pthread_t));
    hb_worker_arg_t arg = {e, cands, n_cand, out, 0};
    if (!threads) return -1;
    for (int32_t i = 0; i < cap; ++i)
        if (pthread_create(&threads[i], NULL, grid_worker, &arg) != 0) {
            cap = i;
            break;
        }
    for (int32_t i = 0; i < cap; ++i) pthread_join(threads[i], NULL);
    free(threads);
    return 0;
}
