export const AppRoles = {
  User: 'User',
  Admin: 'Admin',
} as const;

export type AppRole = (typeof AppRoles)[keyof typeof AppRoles];
