export const environment = {
  production: false,
  /**
   * Relative base URLs so `ng serve` can proxy to the ASP.NET API (port 5006)
   * without browser CORS issues. AI and knowledge routes are served by ASP.NET only.
   */
  apiBaseUrl: '/api',
  aiApiBaseUrl: '/api/ai',
  knowledgeApiBaseUrl: '/api/knowledge',
};
