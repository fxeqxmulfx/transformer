-- Nsight Systems CUDA trace of the seed-11 mask-64 control with eval_every=1.
-- Use updates 21 through 120. Exclude initialization, warmup and the final train score.
CREATE TEMP TABLE calls AS
SELECT r.correlationId AS id, api.value AS api, kernel.value AS kernel,
       r.end - r.start AS host_ns, k.end - k.start AS kernel_ns
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
JOIN StringIds AS api ON api.id = r.nameId
LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON k.correlationId = r.correlationId
LEFT JOIN StringIds AS kernel ON kernel.id = k.shortName;
CREATE INDEX call_ids ON calls(id);
CREATE INDEX api_ids ON calls(api, id);

-- AdamW launches once for E and once for A. Each of the ten subsequent
-- held-out batches reads hits and losses back to the host.
CREATE TEMP TABLE phases AS
WITH updates AS (
    SELECT id, row_number() OVER (ORDER BY id) AS ordinal
    FROM calls WHERE kernel = 'adamw'
), scored AS (
    SELECT ordinal / 2 AS step, id AS updated,
           (SELECT c.id FROM calls AS c WHERE c.id > u.id AND c.api = 'cuMemcpyDtoH_v2'
            ORDER BY c.id LIMIT 1 OFFSET 19) AS scored
    FROM updates AS u WHERE ordinal % 2 = 0
), steps AS (
    SELECT *, lag(scored) OVER (ORDER BY step) AS previous FROM scored
)
SELECT step, 'train' AS phase, previous AS first_exclusive, updated AS last_inclusive
FROM steps WHERE step BETWEEN 21 AND 120
UNION ALL
SELECT step, 'heldout', updated, scored FROM steps WHERE step BETWEEN 21 AND 120;

CREATE TEMP VIEW measured AS
SELECT p.step, p.phase, c.* FROM phases AS p
JOIN calls AS c ON c.id > p.first_exclusive AND c.id <= p.last_inclusive;

SELECT phase, count(DISTINCT step) AS steps, count(kernel) / count(DISTINCT step) AS kernels_per_step,
       round(sum(kernel_ns) / 1000.0 / count(DISTINCT step), 2) AS kernel_us_per_step,
       sum(api = 'cuMemcpyHtoD_v2') / count(DISTINCT step) AS h2d_per_step,
       sum(api = 'cuMemcpyDtoH_v2') / count(DISTINCT step) AS d2h_per_step
FROM measured GROUP BY phase;

SELECT kernel, count(*) AS launches, round(sum(kernel_ns) / 1.0e6, 3) AS gpu_ms,
       round(100.0 * sum(kernel_ns) / (SELECT sum(kernel_ns) FROM measured), 1) AS pct_kernel_time
FROM measured WHERE kernel IS NOT NULL GROUP BY kernel ORDER BY sum(kernel_ns) DESC;

-- Driver durations can include device execution and waiting. They overlap GPU times.
SELECT phase, api, count(*) AS calls, round(sum(host_ns) / 1.0e6, 3) AS host_ms
FROM measured GROUP BY phase, api ORDER BY phase, sum(host_ns) DESC;
