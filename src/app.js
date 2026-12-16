'use strict';

const express = require('express');
const cors = require('cors');
const swaggerUi = require('swagger-ui-express');

const openapiSpec = require('./openapi');
const summarizeRouter = require('./routes/summarize');

function createApp() {
  const app = express();

  app.use(cors());
  app.use(express.json({ limit: '1mb' }));

  // Health check
  app.get('/health', (req, res) => {
    res.status(200).json({ status: 'ok', uptime: process.uptime() });
  });

  // Swagger / OpenAPI docs
  app.use('/docs', swaggerUi.serve, swaggerUi.setup(openapiSpec));
  app.get('/openapi.json', (req, res) => res.json(openapiSpec));

  // API routes
  app.use('/api', summarizeRouter);

  // Root → redirect to docs
  app.get('/', (req, res) => res.redirect('/docs'));

  // Handle malformed JSON bodies gracefully
  // eslint-disable-next-line no-unused-vars
  app.use((err, req, res, next) => {
    if (err && err.type === 'entity.parse.failed') {
      return res.status(400).json({
        error: 'invalid_json',
        message: 'Request body is not valid JSON. Check quotes and commas.',
      });
    }
    return res.status(500).json({
      error: 'internal_error',
      message: 'Something went wrong.',
    });
  });

  return app;
}

module.exports = { createApp };
