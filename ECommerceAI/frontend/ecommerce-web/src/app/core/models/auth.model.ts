export interface AuthResponse {
  userId: string;
  email: string;
  fullName: string;
  roles: string[];
  token: string;
  expiresAtUtc: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface RegisterRequest {
  email: string;
  password: string;
  fullName: string;
}

export interface AuthSession {
  userId: string;
  email: string;
  fullName: string;
  roles: string[];
  token: string;
  expiresAtUtc: string;
}
