export interface Category {
  id: number;
  name: string;
  description: string | null;
  isActive: boolean;
  createdDate: string;
}

export interface CreateCategoryRequest {
  name: string;
  description?: string | null;
}

export interface UpdateCategoryRequest {
  name: string;
  description?: string | null;
  isActive: boolean;
}
