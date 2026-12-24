import { HttpErrorResponse, HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { catchError, throwError } from 'rxjs';
import { ProblemDetails } from '../models';
import { NotificationService } from '../services/notification.service';

export const errorInterceptor: HttpInterceptorFn = (req, next) => {
  const notifications = inject(NotificationService);

  return next(req).pipe(
    catchError((error: unknown) => {
      if (error instanceof HttpErrorResponse && !shouldSuppressToast(error)) {
        notifications.error(resolveMessage(error));
      }

      return throwError(() => error);
    }),
  );
};

function shouldSuppressToast(error: HttpErrorResponse): boolean {
  const url = error.url ?? '';
  if (url.includes('/api/ai')) {
    return true;
  }

  const isAuthEndpoint = url.includes('/auth/');
  return isAuthEndpoint && (error.status === 400 || error.status === 401 || error.status === 409);
}

function resolveMessage(error: HttpErrorResponse): string {
  const body = error.error as ProblemDetails | string | null;

  if (typeof body === 'string' && body.trim()) {
    return body;
  }

  if (body && typeof body === 'object') {
    if (body.errors) {
      const fieldErrors = Object.values(body.errors).flat();
      if (fieldErrors.length > 0) {
        return fieldErrors.join(' ');
      }
    }

    if (body.detail) {
      return body.detail;
    }

    if (body.title) {
      return body.title;
    }
  }

  if (error.status === 0) {
    return 'Unable to reach the API. Check that the backend is running and CORS is configured.';
  }

  return error.message || 'An unexpected error occurred.';
}
