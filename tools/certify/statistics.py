import math

from .identity import identity, require


def sample(task, docs, dataset, seed, count):
    require(len(docs) >= count and len({d['id'] for d in docs}) == len(docs), 'invalid item population')
    def rank(d):
        return identity(['sample-v1', dataset, task, seed, d['id']])
    return sorted(docs, key=rank)[:count]


def binary(values):
    require(values and all(v in (0, 1) for v in values), 'expected binary outcomes')
    n, k = len(values), sum(values)
    p = k / n
    z = 1.96
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    width = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return dict(n=n, correct=int(k), score=p, ci95=[max(0,center-width), min(1,center+width)], method='Wilson')


def summarize(plan, task, rows):
    coverage = dict(plan['samples'][task])
    coverage['n'] = len(coverage.pop('items'))
    metrics = {k: binary([r['metrics'][k] for r in rows]) for k in rows[0]['metrics']}
    primary = 'exact_match,strict-match'
    require(primary in metrics and 'exact_match,flexible-extract' in metrics, 'expected GSM8K extraction metrics')
    return dict(status='COMPLETE', origin='MEASURED', source=f'private/{task}/items',
                coverage=coverage, metric=primary, metrics=metrics,
                unparsed=sum(bool(r['unparsed']) for r in rows), comparison=dict(kind='NO_REFERENCE'),
                summary=[f"{len(rows)}/{coverage['population']} seed {coverage['seed']} · candidate only",
                         *[f"{k} {v['score']:.4f} (95% {v['method']} {v['ci95'][0]:.4f}–{v['ci95'][1]:.4f})"
                           for k,v in sorted(metrics.items())]])
