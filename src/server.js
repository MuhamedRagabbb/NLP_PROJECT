'use strict';

const { createApp } = require('./app');
const config = require('./config');

const app = createApp();

app.listen(config.port, () => {
  console.log(`✅ Arabic Summarizer API running on http://127.0.0.1:${config.port}`);
  console.log(`📖 Swagger docs:   http://127.0.0.1:${config.port}/docs`);
  console.log(`❤️  Health check:  http://127.0.0.1:${config.port}/health`);
  console.log(
    `🔌 Model service:  ${config.modelServiceUrl} ` +
      `(mock fallback: ${config.useMockFallback ? 'ON' : 'OFF'})`
  );
});
