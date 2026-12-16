'use strict';

const axios = require('axios');
const config = require('./config');

/**
 * Calls the Python/FastAPI model service to summarise Arabic text.
 *
 * Expected model service contract:
 *   POST {MODEL_SERVICE_URL}/summarize
 *   body: { "text": "...", "max_length": 130, "min_length": 30 }
 *   response: { "summary": "..." }
 *
 * @param {string} text        The Arabic article to summarise.
 * @param {object} [options]   Optional { maxLength, minLength }.
 * @returns {Promise<{summary: string, source: string}>}
 */
async function summarizeWithModel(text, options = {}) {
  const payload = {
    text,
    max_length: options.maxLength,
    min_length: options.minLength,
  };

  const response = await axios.post(
    `${config.modelServiceUrl}/summarize`,
    payload,
    {
      timeout: config.modelTimeoutMs,
      headers: { 'Content-Type': 'application/json' },
    }
  );

  const data = response.data || {};
  const summary = data.summary || data.result || data.output;

  if (typeof summary !== 'string' || summary.trim().length === 0) {
    throw new Error('Model service returned an empty or invalid summary.');
  }

  return { summary, source: 'model' };
}

module.exports = { summarizeWithModel };
