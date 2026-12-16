'use strict';

const express = require('express');
const { summarizeWithModel } = require('../modelClient');
const config = require('../config');

const router = express.Router();

const MAX_INPUT_CHARS = 20000;

/**
 * POST /api/summarize
 * body: { "text": "<arabic article>", "maxLength"?: number, "minLength"?: number }
 */
router.post('/summarize', async (req, res) => {
  const body = req.body || {};
  const text = body.text;

  if (typeof text !== 'string' || text.trim().length === 0) {
    return res.status(400).json({
      error: 'invalid_input',
      message: 'Field "text" is required and must be a non-empty string.',
    });
  }

  if (text.length > MAX_INPUT_CHARS) {
    return res.status(400).json({
      error: 'input_too_long',
      message: `Field "text" must be at most ${MAX_INPUT_CHARS} characters.`,
    });
  }

  const options = {
    maxLength: Number.isInteger(body.maxLength) ? body.maxLength : undefined,
    minLength: Number.isInteger(body.minLength) ? body.minLength : undefined,
  };

  try {
    const result = await summarizeWithModel(text, options);
    return res.status(200).json({
      summary: result.summary,
      source: result.source,
      inputChars: text.length,
      summaryChars: result.summary.length,
    });
  } catch (err) {
    // Model service unreachable or failed.
    if (config.useMockFallback) {
      // Mock fallback: return the original text so the frontend can keep working
      // until the real model is connected.
      return res.status(200).json({
        summary: text,
        source: 'mock',
        inputChars: text.length,
        summaryChars: text.length,
        note: 'Model service unavailable; returning original text as a mock summary.',
      });
    }

    return res.status(502).json({
      error: 'model_unavailable',
      message: 'The summarisation model service could not be reached.',
      detail: err.message,
    });
  }
});

module.exports = router;
