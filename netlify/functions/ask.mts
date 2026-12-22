import type { Config, Context } from '@netlify/functions'
import fs from 'node:fs'
import path from 'node:path'

interface Chunk {
  text: string
  page: number
  section?: string
}

interface TfIdfData {
  chunks: Chunk[]
  idf: Record<string, number>
  vectors: Array<Record<string, number>>
}

let cachedData: TfIdfData | null = null

function loadData(): TfIdfData | null {
  if (cachedData) return cachedData

  const possiblePaths = [
    path.resolve(process.cwd(), 'data', 'tfidf_data.json'),
    path.resolve(__dirname, '..', '..', 'data', 'tfidf_data.json'),
    path.resolve(__dirname, 'data', 'tfidf_data.json'),
  ]

  for (const p of possiblePaths) {
    if (fs.existsSync(p)) {
      try {
        cachedData = JSON.parse(fs.readFileSync(p, 'utf-8'))
        return cachedData
      } catch (err) {
        console.error('Error loading index from', p, err)
      }
    }
  }

  return null
}

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9]+/g) || []
}

function searchIndex(question: string, data: TfIdfData, topK = 5): Chunk[] {
  const words = tokenize(question)
  const stopwords = new Set([
    'what', 'is', 'the', 'are', 'of', 'in', 'for', 'to', 'and', 'a',
    'an', 'how', 'can', 'i', 'does', 'do', 'at', 'by', 'on', 'with',
  ])
  const meaningful = words.filter((w) => !stopwords.has(w))
  const queryWords = meaningful.length ? meaningful : words

  const counts: Record<string, number> = {}
  for (const w of queryWords) counts[w] = (counts[w] || 0) + 1

  const qVec: Record<string, number> = {}
  let sumSq = 0
  for (const [w, c] of Object.entries(counts)) {
    const val = (c / queryWords.length) * (data.idf[w] || 0)
    qVec[w] = val
    sumSq += val * val
  }
  const norm = Math.sqrt(sumSq)
  if (norm === 0) return []
  for (const w in qVec) qVec[w] /= norm

  const scores: Array<{ score: number; chunk: Chunk }> = []
  for (let i = 0; i < data.vectors.length; i++) {
    const docVec = data.vectors[i]
    let score = 0
    for (const w in qVec) {
      if (docVec[w]) score += qVec[w] * docVec[w]
    }
    scores.push({ score, chunk: data.chunks[i] })
  }

  scores.sort((a, b) => b.score - a.score)
  return scores
    .slice(0, topK)
    .filter((s) => s.score > 0.05)
    .map((s) => s.chunk)
}

export default async (req: Request, context: Context) => {
  if (req.method !== 'POST') {
    return new Response('Method Not Allowed', { status: 405 })
  }

  let question = ''
  try {
    const body = await req.json()
    question = (body.question || '').trim()
  } catch {
    return Response.json({ error: 'Invalid JSON request' }, { status: 400 })
  }

  if (!question) {
    return Response.json({ error: 'Question is required' }, { status: 400 })
  }

  const data = loadData()
  if (!data || !data.chunks || !data.chunks.length) {
    return Response.json({
      answer: 'The knowledge index is not ready. Run `python ingest.py` first.',
      sources: [],
    })
  }

  const best = searchIndex(question, data, 5)
  if (!best.length) {
    return Response.json({
      answer: 'This information is not available in the provided KLH regulations document.',
      sources: [],
    })
  }

  const sources: Array<{ page: number; section: string }> = []
  const seen = new Set<string>()
  for (const item of best) {
    const page = item.page || 1
    const section = item.section || `PDF Page ${page}`
    const key = `${page}-${section}`
    if (!seen.has(key)) {
      seen.add(key)
      sources.push({ page, section })
    }
  }

  const contextParts = best.map(
    (item) =>
      `[PDF page ${item.page} | Section: ${item.section || 'Regulations'}]\n${item.text}`
  )
  const contextText = contextParts.join('\n\n')

  const systemPrompt =
    'You are the KLH Academic Rules Assistant. Answer only using the ' +
    'provided document excerpts. Do not use outside knowledge or guess. ' +
    "If the excerpts do not contain enough information, say: " +
    "'This information is not available in the provided KLH regulations document.' " +
    'Be clear and concise. Cite the PDF page number(s) and section name ' +
    'when the excerpt makes the section identifiable. Never invent a page ' +
    'number or section name.'

  const userPrompt = `Question: ${question}\n\nRetrieved document excerpts:\n${contextText}`

  const getEnv = (key: string) => {
    if (typeof Netlify !== 'undefined' && Netlify.env) {
      return Netlify.env.get(key)
    }
    return process.env[key]
  }

  const gatewayUrl = (getEnv('NETLIFY_AI_GATEWAY_URL') || '').replace(/\/$/, '')
  const gatewayKey = getEnv('NETLIFY_AI_GATEWAY_KEY') || getEnv('GEMINI_API_KEY')

  if (gatewayUrl && gatewayKey) {
    try {
      const response = await fetch(`${gatewayUrl}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${gatewayKey}`,
        },
        body: JSON.stringify({
          model: 'gemini-3.8-flash',
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPrompt },
          ],
          temperature: 0,
        }),
      })

      if (response.ok) {
        const resJson = await response.json()
        const answer = resJson.choices?.[0]?.message?.content || 'No answer generated.'
        return Response.json({ answer, sources })
      }
    } catch (err) {
      console.error('AI Gateway error:', err)
    }
  }

  return Response.json({
    answer: 'Unable to connect to AI Gateway to generate an answer.',
    sources,
  })
}

export const config: Config = {
  path: '/ask',
  preferStatic: false,
}
