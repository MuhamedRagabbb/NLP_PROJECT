'use strict';

require('dotenv').config();

const config = {
  port: parseInt(process.env.PORT, 10) || 3000,
  modelServiceUrl: process.env.MODEL_SERVICE_URL || 'http://127.0.0.1:8000',
  modelTimeoutMs: parseInt(process.env.MODEL_TIMEOUT_MS, 10) || 5000,
  useMockFallback: String(process.env.USE_MOCK_FALLBACK).toLowerCase() !== 'false',
};

module.exports = config;
