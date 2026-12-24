import { toHttpParams } from './http-params';

describe('toHttpParams', () => {
  it('omits null, undefined, and empty values', () => {
    const params = toHttpParams({
      page: 1,
      search: '',
      categoryId: null,
      isActive: undefined,
      status: 'Pending',
    });

    expect(params.get('page')).toBe('1');
    expect(params.get('status')).toBe('Pending');
    expect(params.has('search')).toBe(false);
    expect(params.has('categoryId')).toBe(false);
    expect(params.has('isActive')).toBe(false);
  });

  it('serializes booleans', () => {
    const params = toHttpParams({ isActive: true });
    expect(params.get('isActive')).toBe('true');
  });
});
