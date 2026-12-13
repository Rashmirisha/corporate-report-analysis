import Section from './Section'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

/**
 * Side-by-side financial comparison. Stage 4B: renders the
 * `ComparativeAnalysis.financial_comparison` shape from the Stage 3
 * comparator.
 *
 * Backend contract:
 *   - a: List[ComparisonMetric]  — Company A's metrics
 *   - b: List[ComparisonMetric]  — Company B's metrics
 *   - narrative: str             — the comparator's overall summary line
 *   - narrative_kind: "fact" | "derived" | "insight"
 *   - evidence: List[ComparisonEvidence]
 *
 * Each ComparisonMetric carries `{ metric, value_text, unit?, year_or_period?, evidence[] }`.
 * Missing values use the literal "Not available in the provided reports." sentinel.
 *
 * Rules enforced here:
 *   - NEVER fabricate values. If `value_text` is unavailable, the cell
 *     shows "Not available".
 *   - Evidence IDs are preserved verbatim (`ref_id`) for traceability.
 *   - The two side tables are aligned by metric name (lowercased + trimmed).
 *     Metrics that only exist on one side are still shown in their side's column.
 */
function alignByMetric(a = [], b = []) {
  const map = new Map()
  const keyFor = (metric) => String(metric.metric || '').trim().toLocaleLowerCase()
  for (const m of a) {
    const key = keyFor(m)
    const row = map.get(key) || { a: null, b: null }
    row.a = m
    map.set(key, row)
  }
  for (const m of b) {
    const key = keyFor(m)
    const existing = map.get(key)
    if (existing) {
      existing.b = m
    } else {
      map.set(key, { a: null, b: m })
    }
  }
  return [...map.values()]
}

function numericValue(text) {
  const match = String(text || '').match(/\(?-?\d[\d,]*(?:\.\d+)?\)?/)
  if (!match) return null
  const normalized = match[0].replaceAll(',', '').replace(/[()]/g, '')
  const value = Number(normalized)
  if (!Number.isFinite(value)) return null
  return match[0].startsWith('(') ? -value : value
}

function comparableChartRows(rows) {
  return rows.flatMap(({ a, b }) => {
    if (!a || !b || isUnavailable(a.value_text) || isUnavailable(b.value_text)) return []
    const unitA = String(a.unit || '').trim().toLowerCase()
    const unitB = String(b.unit || '').trim().toLowerCase()
    const periodA = String(a.year_or_period || '').trim().toLowerCase()
    const periodB = String(b.year_or_period || '').trim().toLowerCase()
    if (unitA !== unitB || periodA !== periodB) return []
    const valueA = numericValue(a.value_text)
    const valueB = numericValue(b.value_text)
    return valueA === null || valueB === null
      ? []
      : [{ metric: a.metric, A: valueA, B: valueB, unit: a.unit || '', period: a.year_or_period || '' }]
  })
}

const UNAVAILABLE_SENTINELS = new Set([
  'not available in the provided reports.',
  'not available in the provided report.',
])

function isUnavailable(value) {
  if (typeof value !== 'string') return false
  const t = value.trim().toLowerCase()
  return UNAVAILABLE_SENTINELS.has(t) || t.startsWith('not available')
}

function MetricCell({ metric, isEmpty }) {
  return (
    <div>
      <div
        className={`text-sm ${
          isEmpty ? 'italic text-slate-400' : 'text-slate-800'
        }`}
      >
        {isEmpty ? 'Not available' : metric.value_text}
      </div>
      <div className="text-xs text-slate-500">
        {metric.year_or_period ? `${metric.year_or_period}` : ''}
        {metric.unit ? `${metric.year_or_period ? ' · ' : ''}${metric.unit}` : ''}
      </div>
    </div>
  )
}

export default function FinancialComparison({ comparison = null }) {
  const fc = comparison?.financial_comparison
  const isEmpty = !fc
  const a = Array.isArray(fc?.a) ? fc.a : []
  const b = Array.isArray(fc?.b) ? fc.b : []
  const rows = isEmpty ? [] : alignByMetric(a, b)
  const chartRows = isEmpty ? [] : comparableChartRows(rows)

  return (
    <Section
      title="Financial comparison"
      subtitle="Side-by-side comparison of the financial metrics the comparator extracted for each company."
      isEmpty={isEmpty}
    >
      {!isEmpty ? (
        <div className="space-y-4">
          {fc.narrative ? (
            <p className="rounded-md bg-slate-50 p-3 text-sm text-slate-800">
              {fc.narrative}
            </p>
          ) : null}

          {chartRows.length > 0 ? (
            <div className="rounded-md border border-slate-100 p-3">
              <h3 className="mb-2 text-sm font-medium text-slate-700">Comparable numeric metrics</h3>
              <div className="h-56 w-full" role="img" aria-label="Bar chart of matching metrics with the same unit and period">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartRows} margin={{ top: 8, right: 12, left: -16, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(value, name, item) => [`${value} ${item.payload.unit} ${item.payload.period}`.trim(), name]} />
                    <Legend />
                    <Bar dataKey="A" name={comparison.company_a_name || 'Company A'} fill="#2563eb" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="B" name={comparison.company_b_name || 'Company B'} fill="#059669" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : null}

          <div className="overflow-x-auto">
            <table className="min-w-full">
              <thead>
                <tr className="border-b border-slate-200 text-left">
                  <th className="w-1/3 pb-2 text-xs font-medium uppercase tracking-wide text-slate-500">
                    Metric
                  </th>
                  <th className="w-1/3 pb-2 text-xs font-medium uppercase tracking-wide text-slate-500">
                    Company A
                  </th>
                  <th className="w-1/3 pb-2 text-xs font-medium uppercase tracking-wide text-slate-500">
                    Company B
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.length === 0 ? (
                  <tr>
                    <td colSpan={3} className="py-3 text-sm italic text-slate-400">
                      Not available
                    </td>
                  </tr>
                ) : (
                  rows.map(({ a: aM, b: bM }, idx) => {
                    const metricName = (aM?.metric || bM?.metric || '').trim() || 'Untitled metric'
                    const aEmpty = !aM || isUnavailable(aM.value_text)
                    const bEmpty = !bM || isUnavailable(bM.value_text)
                    return (
                      <tr
                        key={`${metricName}-${idx}`}
                        className="border-b border-slate-100 last:border-b-0"
                      >
                        <th
                          scope="row"
                          className="w-1/3 py-2 pr-4 text-left align-top text-sm font-medium text-slate-700"
                        >
                          {metricName}
                        </th>
                        <td className="w-1/3 py-2 pr-4 align-top">
                          {aEmpty ? (
                            <span className="text-sm italic text-slate-400">Not available</span>
                          ) : (
                            <MetricCell metric={aM} />
                          )}
                        </td>
                        <td className="w-1/3 py-2 align-top">
                          {bEmpty ? (
                            <span className="text-sm italic text-slate-400">Not available</span>
                          ) : (
                            <MetricCell metric={bM} />
                          )}
                        </td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </Section>
  )
}
