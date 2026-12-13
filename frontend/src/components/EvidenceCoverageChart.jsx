import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts'

const SECTIONS = [
  ['Overview', 'company_overview'],
  ['Financial', 'financial_performance'],
  ['Operations', 'operational_information'],
  ['Strategy', 'strategic_information'],
  ['Business', 'business_information'],
]

function evidenceCount(analysis, key) {
  const section = analysis?.[key]
  const base = (section?.evidence || []).length
  const metricEvidence = key === 'financial_performance'
    ? (section?.key_metrics || []).reduce((sum, metric) => sum + (metric.evidence || []).length, 0)
    : 0
  return base + metricEvidence
}

export default function EvidenceCoverageChart({ analyses = {} }) {
  if (!analyses.A && !analyses.B) return null
  const rows = SECTIONS.map(([section, key]) => ({
    section,
    A: evidenceCount(analyses.A, key),
    B: evidenceCount(analyses.B, key),
  }))

  return (
    <section aria-label="Evidence coverage" className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3">
        <h2 className="text-base font-semibold text-slate-900">Evidence by analysis section</h2>
        <p className="text-xs text-slate-500">Count of source citations attached to each company’s analysis.</p>
      </div>
      <div className="h-64 w-full" role="img" aria-label="Grouped bars comparing cited sources across analysis sections">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 8, right: 12, left: -16, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="section" tick={{ fontSize: 12 }} />
            <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
            <Tooltip />
            <Legend />
            <Bar dataKey="A" name={analyses.A?.company_name || 'Company A'} fill="#2563eb" radius={[4, 4, 0, 0]} />
            <Bar dataKey="B" name={analyses.B?.company_name || 'Company B'} fill="#059669" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
