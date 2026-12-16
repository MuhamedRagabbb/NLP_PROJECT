'use strict';

const test = require('node:test');
const assert = require('node:assert');
const http = require('node:http');

const { createApp } = require('../src/app');

function startServer() {
  const app = createApp();
  return new Promise((resolve) => {
    const server = app.listen(0, '127.0.0.1', () => resolve(server));
  });
}

function request(server, method, path, body) {
  const { port } = server.address();
  const data = body ? JSON.stringify(body) : null;
  const options = {
    host: '127.0.0.1',
    port,
    path,
    method,
    headers: { 'Content-Type': 'application/json' },
  };
  return new Promise((resolve, reject) => {
    const req = http.request(options, (res) => {
      let raw = '';
      res.on('data', (c) => (raw += c));
      res.on('end', () => {
        let json = null;
        try {
          json = raw ? JSON.parse(raw) : null;
        } catch {
          json = raw;
        }
        resolve({ status: res.statusCode, body: json });
      });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

test('GET /health returns ok', async () => {
  const server = await startServer();
  try {
    const res = await request(server, 'GET', '/health');
    assert.strictEqual(res.status, 200);
    assert.strictEqual(res.body.status, 'ok');
  } finally {
    server.close();
  }
});

test('POST /api/summarize rejects missing text', async () => {
  const server = await startServer();
  try {
    const res = await request(server, 'POST', '/api/summarize', {});
    assert.strictEqual(res.status, 400);
    assert.strictEqual(res.body.error, 'invalid_input');
  } finally {
    server.close();
  }
});

test('POST /api/summarize returns mock summary when model is down', async () => {
  const server = await startServer();
  try {
    const text = 'هذا نص عربي تجريبي للتلخيص. الجملة الثانية هنا.';
    const res = await request(server, 'POST', '/api/summarize', { text });
    assert.strictEqual(res.status, 200);
    // With no model service running, mock fallback should kick in.
    assert.strictEqual(res.body.source, 'mock');
    assert.strictEqual(res.body.summary, text);
  } finally {
    server.close();
  }
});
