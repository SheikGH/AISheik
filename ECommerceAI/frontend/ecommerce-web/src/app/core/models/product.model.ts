export interface Product {
  id: number;
  name: string;
  description: string | null;
  price: number;
  stockQuantity: number;
  categoryId: number;
  categoryName: string | null;
  imageUrl: string | null;
  createdDate: string;
  updatedDate: string | null;
  isActive: boolean;
}

export interface ProductQuery {
  page?: number;
  pageSize?: number;
  search?: string | null;
  categoryId?: number | null;
  isActive?: boolean | null;
}

export interface CreateProductRequest {
  name: string;
  description?: string | null;
  price: number;
  stockQuantity: number;
  categoryId: number;
  imageUrl?: string | null;
}

export interface UpdateProductRequest {
  name: string;
  description?: string | null;
  price: number;
  stockQuantity: number;
  categoryId: number;
  imageUrl?: string | null;
  isActive: boolean;
}
