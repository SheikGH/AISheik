# Build from the repository root:
#
#   docker build -f frontend/ecommerce-web/Dockerfile .
#
# ng build uses the production configuration. The dev proxy is not included.

FROM node:22-bookworm-slim AS build
WORKDIR /src
COPY frontend/ecommerce-web/package.json frontend/ecommerce-web/package-lock.json ./
RUN npm install -g npm@11.6.2 && npm ci
COPY frontend/ecommerce-web/ ./
RUN npm run build

FROM caddy:2-alpine
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /src/dist/ecommerce-web/browser /srv/www
EXPOSE 443
