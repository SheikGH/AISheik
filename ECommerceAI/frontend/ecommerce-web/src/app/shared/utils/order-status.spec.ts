import { nextOrderStatuses } from './order-status';

describe('nextOrderStatuses', () => {
  it('returns allowed transitions from backend rules', () => {
    expect(nextOrderStatuses('Pending')).toEqual(['Processing', 'Cancelled']);
    expect(nextOrderStatuses('Processing')).toEqual(['Shipped', 'Cancelled']);
    expect(nextOrderStatuses('Shipped')).toEqual(['Delivered']);
    expect(nextOrderStatuses('Delivered')).toEqual([]);
    expect(nextOrderStatuses('Cancelled')).toEqual([]);
  });
});
