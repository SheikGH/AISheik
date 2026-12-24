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
  PASSWORD_PATTERN,
} from '../../core/config/app.constants';
import { AuthService } from '../../core/services/auth.service';
import { NotificationService } from '../../core/services/notification.service';
import { ProblemDetails } from '../../core/models';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { resolveReturnUrl } from '../../shared/utils/return-url';

@Component({
  selector: 'app-register-page',
  standalone: true,
  imports: [ReactiveFormsModule, RouterLink, UiButton],
  templateUrl: './register.page.html',
})
export class RegisterPage {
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
    fullName: [
      '',
      [Validators.required, Validators.maxLength(AUTH_FIELD_LIMITS.fullNameMax)],
    ],
    email: [
      '',
      [Validators.required, Validators.email, Validators.maxLength(AUTH_FIELD_LIMITS.emailMax)],
    ],
    password: [
      '',
      [
        Validators.required,
        Validators.minLength(AUTH_FIELD_LIMITS.passwordMin),
        Validators.maxLength(AUTH_FIELD_LIMITS.passwordMax),
        Validators.pattern(PASSWORD_PATTERN),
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
      .register(this.form.getRawValue())
      .pipe(finalize(() => this.submitting.set(false)))
      .subscribe({
        next: () => {
          this.notifications.success('Account created successfully.');
          const returnUrl = resolveReturnUrl(this.returnUrl, '/');
          void this.router.navigateByUrl(
            returnUrl.startsWith('/admin') ? '/' : returnUrl,
          );
        },
        error: (error: unknown) => {
          this.formError.set(this.resolveError(error));
        },
      });
  }

  protected controlInvalid(name: 'fullName' | 'email' | 'password'): boolean {
    const control = this.form.controls[name];
    return control.invalid && control.touched;
  }

  protected passwordHint(): string {
    const control = this.form.controls.password;
    if (!control.touched || control.valid) {
      return '';
    }

    if (control.hasError('required')) {
      return 'Password is required.';
    }
    if (control.hasError('minlength') || control.hasError('maxlength')) {
      return `Password must be ${AUTH_FIELD_LIMITS.passwordMin}-${AUTH_FIELD_LIMITS.passwordMax} characters.`;
    }
    if (control.hasError('pattern')) {
      return 'Password must include uppercase, lowercase, and a number.';
    }

    return 'Enter a valid password.';
  }

  private resolveError(error: unknown): string {
    if (error instanceof HttpErrorResponse) {
      const body = error.error as ProblemDetails | null;
      if (body?.errors) {
        const messages = Object.values(body.errors).flat();
        if (messages.length > 0) {
          return messages.join(' ');
        }
      }
      if (body?.detail) {
        return body.detail;
      }
      if (body?.title) {
        return body.title;
      }
      if (error.status === 409) {
        return 'An account with this email already exists.';
      }
    }

    return 'Unable to create your account. Please try again.';
  }
}
