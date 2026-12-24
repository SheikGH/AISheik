import { environment as activeEnvironment } from './environment';
import { environment as developmentEnvironment } from './environment.development';

/**
 * `ng test` may replace environment.ts with the development file.
 * Both files use relative /api. proxy.conf.json still forwards that path to :5006.
 * Neither file may call Python :8001.
 */
describe('AI environment security (Phase 6)', () => {
  it('active environment calls ASP.NET on a relative /api path', () => {
    expect(activeEnvironment.apiBaseUrl).toBe('/api');
    expect(activeEnvironment.aiApiBaseUrl).toBe('/api/ai');
    expect(activeEnvironment.knowledgeApiBaseUrl).toBe('/api/knowledge');
    expect(activeEnvironment.aiApiBaseUrl).not.toContain('8001');
    expect(activeEnvironment.apiBaseUrl).not.toContain('localhost:5006');
  });

  it('development AI URLs are relative /api paths (proxied to ASP.NET)', () => {
    expect(developmentEnvironment.production).toBe(false);
    expect(developmentEnvironment.apiBaseUrl).toBe('/api');
    expect(developmentEnvironment.aiApiBaseUrl).toBe('/api/ai');
    expect(developmentEnvironment.knowledgeApiBaseUrl).toBe('/api/knowledge');
    expect(developmentEnvironment.aiApiBaseUrl).not.toContain('8001');
  });
});
