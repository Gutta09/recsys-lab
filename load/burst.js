// Load profile that makes the autoscaler earn its keep.
//
//   k6 run load/burst.js
//   k6 run -e EXPLAIN=true load/burst.js     // SHAP on the hot path
//
// Watch it scale in another terminal:
//   kubectl get hpa recsys-api -w
//
// The shape is deliberate: a calm baseline, a hard 10x burst, then back to
// calm. Recommendation traffic really does look like this (a campaign email
// goes out, a batch job kicks off), and it's the shape that exposes the gap
// between reacting to CPU and reacting to request rate.
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend } from 'k6/metrics';

const rankLatency = new Trend('rank_latency', true);

const HOST = __ENV.HOST || 'http://localhost';
const HOST_HEADER = __ENV.HOST_HEADER || 'recsys.localtest.me';
const EXPLAIN = __ENV.EXPLAIN || 'false';
const MAX_USER = parseInt(__ENV.MAX_USER || '600', 10);

export const options = {
  scenarios: {
    burst: {
      executor: 'ramping-vus',
      startVUs: 2,
      stages: [
        { duration: '30s', target: 2 },   // baseline
        { duration: '15s', target: 40 },  // burst
        { duration: '90s', target: 40 },  // sustained — HPA should add pods here
        { duration: '15s', target: 2 },   // drop
        { duration: '60s', target: 2 },   // cooldown — scale-down is deliberately slow
      ],
      gracefulRampDown: '10s',
    },
  },
  thresholds: {
    // The point of autoscaling: latency holds even as load multiplies.
    http_req_failed: ['rate<0.01'],
    'rank_latency{expected_response:true}': ['p(95)<1500'],
  },
};

export default function () {
  const userId = Math.floor(Math.random() * MAX_USER) + 1;
  const res = http.get(
    `${HOST}/recommend/${userId}?k=10&explain=${EXPLAIN}`,
    { headers: { Host: HOST_HEADER }, tags: { name: 'recommend' } },
  );

  check(res, {
    'status 200': (r) => r.status === 200,
    'returned items': (r) => {
      if (r.status !== 200) return false;
      try {
        return JSON.parse(r.body).items.length > 0;
      } catch {
        return false;
      }
    },
  });

  rankLatency.add(res.timings.duration);
  sleep(0.3);
}
