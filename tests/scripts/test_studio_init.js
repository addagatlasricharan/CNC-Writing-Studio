const fs = require('fs');

// Create a mock document and window
const elements = {};
function createMockElement(id) {
  return {
    id,
    classList: { add: () => {}, remove: () => {}, toggle: () => {} },
    addEventListener: (ev, fn) => {},
    style: {},
    appendChild: () => {},
    innerHTML: '',
    textContent: '',
    value: '',
    checked: false,
    files: [],
    focus: () => {},
    blur: () => {},
    getContext: () => ({
      clearRect: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      arc: () => {},
      fill: () => {},
      setLineDash: () => {},
    })
  };
}

global.document = {
  getElementById: (id) => {
    if (!elements[id]) {
      elements[id] = createMockElement(id);
    }
    return elements[id];
  },
  createElement: (tag) => createMockElement(tag),
  readyState: 'complete',
  addEventListener: () => {}
};

global.window = {
  location: { port: '8000', origin: 'http://localhost:8000' },
  addEventListener: () => {},
  studioApp: null
};

global.fetch = async () => ({
  ok: true,
  json: async () => ({
    machine: {
      profile_name: 'Default',
      work_area_x_max: 300,
      work_area_y_max: 220,
      feed_rate_draw: 1200,
      feed_rate_travel: 3000,
      pen_mechanism: 'servo',
      pen_up_z: 5,
      pen_down_z: 0,
      pen_up_command: 'M3 S0',
      pen_down_command: 'M3 S1000',
      pen_delay_ms: 150,
      optimize_travel: true,
    },
    fluidnc: {
      ip_address: '192.168.1.100',
      use_mock: true,
    },
    state: 'Idle',
    mpos: [0, 0, 0],
    connected: true,
    is_mock: true
  })
});

// Read studio.js and api.js
// Convert ES module imports to testable form
let apiJs = fs.readFileSync('frontend/services/api.js', 'utf8');
apiJs = apiJs.replace('export class StudioAPI', 'class StudioAPI');

let studioJs = fs.readFileSync('frontend/app/studio.js', 'utf8');
studioJs = studioJs.replace("import { StudioAPI } from '../services/api.js';", "");

const combined = apiJs + '\n' + studioJs;

try {
  eval(combined);
  console.log('Successfully evaluated studio.js! window.studioApp:', !!global.window.studioApp);
} catch (err) {
  console.error('Error during studio.js initialization:', err);
}
