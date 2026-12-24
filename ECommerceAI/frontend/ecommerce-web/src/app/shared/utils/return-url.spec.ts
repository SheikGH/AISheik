import { resolveReturnUrl } from './return-url';

describe('resolveReturnUrl', () => {
  it('allows relative app paths', () => {
    expect(resolveReturnUrl('/cart')).toBe('/cart');
    expect(resolveReturnUrl('/products/12')).toBe('/products/12');
  });

  it('rejects unsafe external targets', () => {
    expect(resolveReturnUrl('https://evil.example')).toBe('/');
    expect(resolveReturnUrl('//evil.example')).toBe('/');
    expect(resolveReturnUrl('cart')).toBe('/');
  });
});
