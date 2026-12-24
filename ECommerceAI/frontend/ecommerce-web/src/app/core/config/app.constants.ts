export const APP_NAME = 'ECommerceAI';

export const AUTH_STORAGE_KEY = 'ecommerceai.auth';

export const PAGINATION = {
  defaultPage: 1,
  defaultPageSize: 10,
  maxPageSize: 50,
} as const;

/** Mirrors backend FieldLengths + Identity password options. */
export const AUTH_FIELD_LIMITS = {
  emailMax: 256,
  fullNameMax: 150,
  passwordMin: 8,
  passwordMax: 100,
} as const;

/** Digit + lower + upper required; non-alphanumeric not required. */
export const PASSWORD_PATTERN = /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d).+$/;

export const PRODUCT_FIELD_LIMITS = {
  nameMax: 200,
  descriptionMax: 2000,
  imageUrlMax: 500,
} as const;

export const CATEGORY_FIELD_LIMITS = {
  nameMax: 100,
  descriptionMax: 500,
} as const;
