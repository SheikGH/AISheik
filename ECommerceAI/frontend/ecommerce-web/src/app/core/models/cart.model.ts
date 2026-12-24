export interface Cart {
  id: number;
  customerId: string;
  createdDate: string;
  updatedDate: string | null;
  total: number;
  items: CartItem[];
}

export interface CartItem {
  id: number;
  productId: number;
  productName: string;
  unitPrice: number;
  quantity: number;
  lineTotal: number;
  imageUrl: string | null;
  stockQuantity: number;
  isProductActive: boolean;
}

export interface AddCartItemRequest {
  productId: number;
  quantity: number;
}

export interface UpdateCartItemRequest {
  quantity: number;
}
