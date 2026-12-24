import { HttpErrorResponse } from '@angular/common/http';
import { Component, inject, signal } from '@angular/core';
import {
  FormBuilder,
  ReactiveFormsModule,
  Validators,
} from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import { finalize } from 'rxjs';
import {
  AUTH_FIELD_LIMITS,
} from '../../core/config/app.constants';
import { AuthService } from '../../core/services/auth.service';
import { NotificationService } from '../../core/services/notification.service';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { resolveReturnUrl } from '../../shared/utils/return-url';

@Component({
  selector: 'app-login-page',
  standalone: true,
  imports: [ReactiveFormsModule, RouterLink, UiButton],
  templateUrl: './login.page.html',
})
export class LoginPage {
  private readonly fb = inject(FormBuilder);
  private readonly auth = inject(AuthService);
  private readonly notifications = inject(NotificationService);
  private readonly router = inject(Router);
  private readonly route = inject(ActivatedRoute);

  protected readonly submitting = signal(false);
  protected readonly formError = signal<string | null>(null);
  protected readonly limits = AUTH_FIELD_LIMITS;
  protected readonly returnUrl = this.route.snapshot.queryParamMap.get('returnUrl');

  protected readonly form = this.fb.nonNullable.group({
    email: ['', [Validators.required, Validators.email, Validators.maxLength(AUTH_FIELD_LIMITS.emailMax)]],
    password: [
      '',
      [
        Validators.required,
        Validators.maxLength(AUTH_FIELD_LIMITS.passwordMax),
      ],
    ],
  });

  protected submit(): void {
    this.formError.set(null);
    this.form.markAllAsTouched();

    if (this.form.invalid) {
      return;
    }

    this.submitting.set(true);
    this.auth
      .login(this.form.getRawValue())
      .pipe(finalize(() => this.submitting.set(false)))
      .subscribe({
        next: () => {
          this.notifications.success('Signed in successfully.');
          void this.router.navigateByUrl(this.resolvePostLoginUrl());
        },
        error: (error: unknown) => {
          this.formError.set(this.resolveError(error));
        },
      });
  }

  protected controlInvalid(name: 'email' | 'password'): boolean {
    const control = this.form.controls[name];
    return control.invalid && control.touched;
  }

  private resolvePostLoginUrl(): string {
    const fallback = this.auth.homePath();
    const returnUrl = resolveReturnUrl(
      this.route.snapshot.queryParamMap.get('returnUrl'),
      fallback,
    );

    if (this.auth.isAdmin() && !returnUrl.startsWith('/admin')) {
      return fallback;
    }

    if (this.auth.isUser() && returnUrl.startsWith('/admin')) {
      return '/';
    }

    return returnUrl;
  }

  private resolveError(error: unknown): string {
    if (error instanceof HttpErrorResponse) {
      const body = error.error as { detail?: string; title?: string } | null;
      if (body?.detail) {
        return body.detail;
      }
      if (body?.title) {
        return body.title;
      }
      if (error.status === 401) {
        return 'Invalid email or password.';
      }
    }

    return 'Unable to sign in. Please try again.';
  }
}
