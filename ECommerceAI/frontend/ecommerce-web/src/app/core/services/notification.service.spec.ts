import { TestBed } from '@angular/core/testing';
import { NotificationService } from './notification.service';

describe('NotificationService', () => {
  beforeEach(() => {
    TestBed.configureTestingModule({});
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('stores and dismisses notifications', () => {
    const service = TestBed.inject(NotificationService);

    service.success('Saved');
    expect(service.notifications().length).toBe(1);
    expect(service.notifications()[0]?.tone).toBe('success');

    const id = service.notifications()[0]!.id;
    service.dismiss(id);
    expect(service.notifications().length).toBe(0);
  });

  it('auto-dismisses after timeout', () => {
    const service = TestBed.inject(NotificationService);

    service.error('Failed');
    expect(service.notifications().length).toBe(1);

    vi.advanceTimersByTime(5000);
    expect(service.notifications().length).toBe(0);
  });
});
