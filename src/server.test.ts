import { afterEach, describe, expect, it } from 'bun:test'
import { handleRequest } from './server.js'

const originalFetch = globalThis.fetch
const originalEnv = {
  OPENROUTER_API_KEY: process.env.OPENROUTER_API_KEY,
  OPENROUTER_MODEL: process.env.OPENROUTER_MODEL,
  OPENROUTER_REASONING_EFFORT: process.env.OPENROUTER_REASONING_EFFORT,
  OPENROUTER_REQUIRE_PARAMETERS: process.env.OPENROUTER_REQUIRE_PARAMETERS,
  RUSTFS_ENDPOINT: process.env.RUSTFS_ENDPOINT,
  INTERPRETER_MAX_TEXT_BYTES: process.env.INTERPRETER_MAX_TEXT_BYTES,
  INTERPRETER_MAX_DIRECT_TEXT_BYTES: process.env.INTERPRETER_MAX_DIRECT_TEXT_BYTES,
}

afterEach(() => {
  globalThis.fetch = originalFetch
  for (const [name, value] of Object.entries(originalEnv)) {
    if (value === undefined) delete process.env[name]
    else process.env[name] = value
  }
})

function post(path: string, body: unknown): Request {
  return new Request('http://interpreter.local' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

describe('interpreter API', () => {
  it('validates caller schemas before the OCR job starts', async () => {
    const response = await handleRequest(post('/validate-schema', {
      schema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false },
    }))
    expect(response.status).toBe(200)
    expect(await response.json()).toEqual({ valid: true })

    const invalid = await handleRequest(post('/validate-schema', { schema: { type: 'not-json-schema-type' } }))
    expect(invalid.status).toBe(400)

    const notStrict = await handleRequest(post('/validate-schema', {
      schema: { type: 'object', properties: { name: { type: 'string' }, age: { type: 'number' } }, required: ['name'], additionalProperties: false },
    }))
    expect(notStrict.status).toBe(400)
    expect((await notStrict.json()).detail).toContain("faltan: age")
  })

  it('rejects a schema missing from required before calling OpenRouter (strict mode)', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    let fetchCount = 0
    globalThis.fetch = (async () => { fetchCount++; return new Response('document') }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object', properties: { name: { type: 'string' }, descripcion: { type: 'string' } }, required: ['name'], additionalProperties: false },
    }))

    expect(response.status).toBe(400)
    expect((await response.json()).detail).toContain('descripcion')
    expect(fetchCount).toBe(0)
  })

  it('allows disabling the strict-mode schema check for non-OpenAI providers', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    process.env.OPENROUTER_STRICT_SCHEMA_CHECK = 'false'
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      if (String(input).startsWith('http://rustfs.local:9000/')) return new Response('document')
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'Ada' }) } }] })
    }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object', properties: { name: { type: 'string' }, descripcion: { type: 'string' } }, required: ['name'] },
    }))
    delete process.env.OPENROUTER_STRICT_SCHEMA_CHECK

    expect(response.status).toBe(200)
  })

  it('downloads only from configured RustFS and validates OpenRouter output with AJV', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    process.env.OPENROUTER_MODEL = 'test/model'
    process.env.OPENROUTER_REASONING_EFFORT = 'low'
    const requests: Array<{ url: string; body?: Record<string, unknown> }> = []
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : undefined
      requests.push({ url, body })
      if (url.startsWith('http://rustfs.local:9000/')) return new Response('Nombre: Ada')
      return Response.json({
        id: 'gen-123',
        model: 'test/model',
        provider: 'test-provider',
        usage: {
          prompt_tokens: 12,
          completion_tokens: 5,
          total_tokens: 17,
          cost: 0.0002,
          prompt_tokens_details: { cached_tokens: 2 },
        },
        choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'Ada' }) } }],
      })
    }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false },
    }))

    expect(response.status).toBe(200)
    expect(await response.json()).toEqual({
      result: { name: 'Ada' },
      usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17, cost: 0.0002 },
    })
    expect(requests).toHaveLength(2)
    expect(requests[1].url).toBe('https://openrouter.ai/api/v1/chat/completions')
    expect(requests[1].body?.reasoning).toEqual({ effort: 'low' })
    expect(requests[1].body?.provider).toEqual({ require_parameters: true })
    expect(requests[1].body?.usage).toEqual({ include: true })
  })

  it('rejects arbitrary download URLs and output that fails AJV', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    let fetchCount = 0
    globalThis.fetch = (async () => {
      fetchCount++
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'wrong type' }) } }] })
    }) as typeof fetch

    const blocked = await handleRequest(post('/interpret', {
      text_url: 'http://127.0.0.1:8080/secret',
      schema: { type: 'object' },
    }))
    expect(blocked.status).toBe(400)
    expect(fetchCount).toBe(0)

    globalThis.fetch = (async (input: RequestInfo | URL) => {
      fetchCount++
      return String(input).startsWith('http://rustfs.local:9000/')
        ? new Response('document')
        : Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 5 }) } }] })
    }) as typeof fetch
    const invalidOutput = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false },
    }))
    expect(invalidOutput.status).toBe(502)
    expect((await invalidOutput.json()).detail).toContain('no cumple el schema')
  })

  it('returns OpenRouter usage when the response is truncated by the token limit', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      if (String(input).startsWith('http://rustfs.local:9000/')) return new Response('document')
      return Response.json({
        usage: { prompt_tokens: 100, completion_tokens: 4096, total_tokens: 4196, cost: 0.0025 },
        choices: [{ finish_reason: 'length', message: { content: '{"name":' } }],
      })
    }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object' },
    }))

    expect(response.status).toBe(502)
    expect(await response.json()).toEqual({
      detail: 'OpenRouter no devolvió una respuesta completa',
      code: 'incomplete_response',
      usage: { cost: 0.0025, prompt_tokens: 100, completion_tokens: 4096, total_tokens: 4196 },
    })
  })

  it('uses system_prompt when provided, the default extraction prompt otherwise', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    const systemContents: unknown[] = []
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.startsWith('http://rustfs.local:9000/')) return new Response('Nombre: Ada')
      const body = JSON.parse(String(init?.body)) as { messages: Array<{ role: string; content: unknown }> }
      systemContents.push(body.messages[0].content)
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'Ada' }) } }] })
    }) as typeof fetch

    const schema = { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false }
    const textUrl = 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private'

    const withDefault = await handleRequest(post('/interpret', { text_url: textUrl, schema }))
    expect(withDefault.status).toBe(200)
    expect(String(systemContents[0])).toContain('Extrae los datos del documento')

    const withCustom = await handleRequest(post('/interpret', { text_url: textUrl, schema, system_prompt: 'Genera un guion de podcast.' }))
    expect(withCustom.status).toBe(200)
    expect(systemContents[1]).toBe('Genera un guion de podcast.')

    const invalidType = await handleRequest(post('/interpret', { text_url: textUrl, schema, system_prompt: 42 }))
    expect(invalidType.status).toBe(400)

    const tooLong = await handleRequest(post('/interpret', { text_url: textUrl, schema, system_prompt: 'x'.repeat(4001) }))
    expect(tooLong.status).toBe(400)
    expect(systemContents).toHaveLength(2)
  })

  it('limits downloaded OCR text size', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    process.env.INTERPRETER_MAX_TEXT_BYTES = '3'
    globalThis.fetch = (async () => new Response('large')) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'string' },
    }))
    expect(response.status).toBe(413)
  })

  it('classifies an invalid_json_schema provider error as schema_incompatible instead of a generic provider_error', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      if (String(input).startsWith('http://rustfs.local:9000/')) return new Response('document')
      return Response.json(
        {
          error: {
            message: 'Provider returned error',
            code: 400,
            metadata: {
              raw: '{"error":{"message":"Invalid schema for response_format"}}',
              provider_name: 'Azure',
              provider_error_code: 'invalid_json_schema',
            },
          },
        },
        { status: 400 },
      )
    }) as typeof fetch

    // additionalProperties: false ya no deja pasar este caso por la validación previa,
    // así que forzamos el fallo con un schema boolean (true = acepta todo, sin validación estricta).
    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: true,
    }))

    expect(response.status).toBe(400)
    expect((await response.json()).detail).toContain('schema_incompatible')
  })

  it('classifies "no endpoints found" errors as a retryable 503 instead of a generic 502', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      if (String(input).startsWith('http://rustfs.local:9000/')) return new Response('document')
      return Response.json(
        { error: { message: 'No endpoints found that can handle the requested parameters.', code: 'no_endpoints' } },
        { status: 404 },
      )
    }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object' },
    }))

    expect(response.status).toBe(503)
    expect((await response.json()).detail).toContain('no_compatible_provider')
  })

  it('allows disabling provider.require_parameters via env var', async () => {
    process.env.RUSTFS_ENDPOINT = 'http://rustfs.local:9000'
    process.env.OPENROUTER_API_KEY = 'test-key'
    process.env.OPENROUTER_REQUIRE_PARAMETERS = 'false'
    const requests: Array<{ body?: Record<string, unknown> }> = []
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : undefined
      requests.push({ body })
      if (String(input).startsWith('http://rustfs.local:9000/')) return new Response('document')
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: '{}' } }] })
    }) as typeof fetch

    await handleRequest(post('/interpret', {
      text_url: 'http://rustfs.local:9000/ocr-results/doc.txt?signature=private',
      schema: { type: 'object' },
    }))

    expect(requests[1].body?.provider).toEqual({ require_parameters: false })
  })

  it('accepts text directly without downloading from RustFS', async () => {
    process.env.OPENROUTER_API_KEY = 'test-key'
    const requests: Array<{ url: string; body?: Record<string, unknown> }> = []
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push({ url: String(input), body: init?.body ? JSON.parse(init.body) as Record<string, unknown> : undefined })
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'Ada' }) } }] })
    }) as typeof fetch

    const response = await handleRequest(post('/interpret', {
      text: 'Nombre: Ada',
      schema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false },
    }))

    expect(response.status).toBe(200)
    expect(await response.json()).toEqual({ result: { name: 'Ada' }, usage: { cost: null, prompt_tokens: null, completion_tokens: null, total_tokens: null } })
    expect(requests).toHaveLength(1)
    expect(requests[0].url).toBe('https://openrouter.ai/api/v1/chat/completions')
  })

  it('rejects ambiguous or oversized direct text before calling OpenRouter', async () => {
    process.env.OPENROUTER_API_KEY = 'test-key'
    process.env.INTERPRETER_MAX_DIRECT_TEXT_BYTES = '10'
    let fetchCount = 0
    globalThis.fetch = (async () => { fetchCount++; return new Response('x') }) as typeof fetch
    const schema = { type: 'object', properties: { name: { type: 'string' } }, required: ['name'], additionalProperties: false }

    const both = await handleRequest(post('/interpret', { text: 'hola', text_url: 'http://rustfs.local:9000/x', schema }))
    expect(both.status).toBe(400)
    expect((await both.json()).code).toBe('ambiguous_text_source')

    const big = await handleRequest(post('/interpret', { text: 'x'.repeat(11), schema }))
    expect(big.status).toBe(413)
    expect((await big.json()).code).toBe('text_too_large')

    const neither = await handleRequest(post('/interpret', { schema }))
    expect(neither.status).toBe(400)
    expect((await neither.json()).code).toBe('text_source_required')

    expect(fetchCount).toBe(0)
    delete process.env.INTERPRETER_MAX_DIRECT_TEXT_BYTES
  })

  it('validates 2020-12 schemas and strips the dialect URI before the provider call', async () => {
    process.env.OPENROUTER_API_KEY = 'test-key'
    const requests: Array<{ body?: Record<string, unknown> }> = []
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push({ body: init?.body ? JSON.parse(init.body) as Record<string, unknown> : undefined })
      return Response.json({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ name: 'Ada' }) } }] })
    }) as typeof fetch
    const schema = {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      $id: 'example/guion',
      type: 'object',
      properties: { name: { type: 'string' } },
      required: ['name'],
      additionalProperties: false,
    }

    const validated = await handleRequest(post('/validate-schema', { schema }))
    expect(validated.status).toBe(200)

    const response = await handleRequest(post('/interpret', { text: 'Nombre: Ada', schema }))
    expect(response.status).toBe(200)
    const sent = (requests[0].body?.response_format as Record<string, any>).json_schema.schema
    expect(sent.$schema).toBeUndefined()
    expect(sent.$id).toBeUndefined()
    expect(sent.properties).toEqual({ name: { type: 'string' } })
  })

  it('includes code alongside the unchanged detail in schema errors', async () => {
    const response = await handleRequest(post('/validate-schema', {
      schema: { type: 'object', properties: { name: { type: 'string' }, age: { type: 'number' } }, required: ['name'], additionalProperties: false },
    }))
    expect(response.status).toBe(400)
    const body = await response.json()
    expect(body.detail).toContain('faltan: age')
    expect(body.code).toBe('invalid_schema')
  })
})
