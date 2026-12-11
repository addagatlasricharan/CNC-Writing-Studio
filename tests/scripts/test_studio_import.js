// Mock minimal browser globals
globalThis.window = globalThis;
globalThis.window.location = { port: '8000', origin: 'http://localhost:8000' };
globalThis.document = {
  readyState: 'complete',
  addEventListener: (event, cb) => cb(),
  getElementById: (id) => {
    return {
      id,
      style: {},
      classList: {
        add: () => {},
        remove: () => {},
        contains: () => false,
      },
      addEventListener: () => {},
      value: '',
      textContent: '',
      checked: false,
    };
  },
  createElement: () => ({ style: {}, appendChild: () => {} }),
};

try {
  await import('../frontend/app/studio.js');
  console.log('SUCCESS: studio.js imported and executed without errors!');
} catch (e) {
  console.error('ERROR importing studio.js:', e);
}
