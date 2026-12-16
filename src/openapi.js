'use strict';

const config = require('./config');

const openapiSpec = {
  openapi: '3.0.3',
  info: {
    title: 'Arabic Article Summarizer API',
    version: '1.0.0',
    description:
      'Backend API for summarising Arabic articles. It forwards the text to a ' +
      'Python/FastAPI model service and returns the generated summary. If the ' +
      'model service is unavailable and the mock fallback is enabled, it returns ' +
      'the original text as a mock summary (source: "mock").',
  },
  servers: [{ url: `http://127.0.0.1:${config.port}` }],
  paths: {
    '/health': {
      get: {
        summary: 'Health check',
        description: 'Returns the service status. Use this to confirm the API is running.',
        responses: {
          200: {
            description: 'Service is up.',
            content: {
              'application/json': {
                schema: { $ref: '#/components/schemas/HealthResponse' },
                example: { status: 'ok', uptime: 12.34 },
              },
            },
          },
        },
      },
    },
    '/api/summarize': {
      post: {
        summary: 'Summarise an Arabic article',
        description:
          'Send an Arabic article in the "text" field. Returns a summary. ' +
          '`source` is "model" for a real summary or "mock" when the model ' +
          'service is unavailable and the fallback is used.',
        requestBody: {
          required: true,
          content: {
            'application/json': {
              schema: { $ref: '#/components/schemas/SummarizeRequest' },
              example: {
                text:
                  'شهدت مدينة القاهرة اليوم افتتاح معرض الكتاب الدولي بحضور عدد كبير من ' +
                  'الكتاب والمثقفين من مختلف الدول العربية، حيث يستمر المعرض لمدة أسبوعين ' +
                  'ويضم آلاف العناوين في مختلف المجالات.',
                maxLength: 130,
                minLength: 30,
              },
            },
          },
        },
        responses: {
          200: {
            description: 'Summary generated (real or mock).',
            content: {
              'application/json': {
                schema: { $ref: '#/components/schemas/SummarizeResponse' },
                example: {
                  summary: 'افتتاح معرض الكتاب الدولي بالقاهرة بحضور كتاب ومثقفين عرب.',
                  source: 'model',
                  inputChars: 210,
                  summaryChars: 58,
                },
              },
            },
          },
          400: {
            description: 'Invalid input.',
            content: {
              'application/json': {
                schema: { $ref: '#/components/schemas/ErrorResponse' },
                example: {
                  error: 'invalid_input',
                  message: 'Field "text" is required and must be a non-empty string.',
                },
              },
            },
          },
          502: {
            description: 'Model service unavailable (only when mock fallback is disabled).',
            content: {
              'application/json': {
                schema: { $ref: '#/components/schemas/ErrorResponse' },
              },
            },
          },
        },
      },
    },
  },
  components: {
    schemas: {
      HealthResponse: {
        type: 'object',
        properties: {
          status: { type: 'string', example: 'ok' },
          uptime: { type: 'number', example: 12.34 },
        },
      },
      SummarizeRequest: {
        type: 'object',
        required: ['text'],
        properties: {
          text: {
            type: 'string',
            description: 'The Arabic article to summarise.',
          },
          maxLength: {
            type: 'integer',
            description: 'Optional maximum length of the summary (passed to the model).',
          },
          minLength: {
            type: 'integer',
            description: 'Optional minimum length of the summary (passed to the model).',
          },
        },
      },
      SummarizeResponse: {
        type: 'object',
        properties: {
          summary: { type: 'string' },
          source: {
            type: 'string',
            enum: ['model', 'mock'],
            description: '"model" = real summary, "mock" = fallback (original text).',
          },
          inputChars: { type: 'integer' },
          summaryChars: { type: 'integer' },
          note: { type: 'string' },
        },
      },
      ErrorResponse: {
        type: 'object',
        properties: {
          error: { type: 'string' },
          message: { type: 'string' },
          detail: { type: 'string' },
        },
      },
    },
  },
};

module.exports = openapiSpec;
