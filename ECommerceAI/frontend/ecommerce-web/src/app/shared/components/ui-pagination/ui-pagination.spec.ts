import { ComponentFixture, TestBed } from '@angular/core/testing';
import { UiPagination } from './ui-pagination';

describe('UiPagination', () => {
  let fixture: ComponentFixture<UiPagination>;
  let component: UiPagination;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [UiPagination],
    }).compileComponents();

    fixture = TestBed.createComponent(UiPagination);
    component = fixture.componentInstance;
    component.page = 2;
    component.totalPages = 5;
    component.totalCount = 48;
    fixture.detectChanges();
  });

  it('renders page summary', () => {
    expect(fixture.nativeElement.textContent).toContain('Page 2 of 5');
    expect(fixture.nativeElement.textContent).toContain('48 items');
  });

  it('emits page changes for next and previous', () => {
    const emitted: number[] = [];
    component.pageChange.subscribe((page) => emitted.push(page));

    component['go'](3);
    component['go'](1);

    expect(emitted).toEqual([3, 1]);
  });
});
