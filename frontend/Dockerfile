# StudyCraft AI — Frontend Multi-Stage Release Dockerfile
# Stage 1: Build static SPA bundle with locked dependencies
FROM node:22-alpine AS builder

WORKDIR /build

# Same-origin proxy path so browser calls /api/* via Nginx without hardcoding localhost:8000.
# NEVER pass GEMINI_API_KEY via VITE_* build args.
ARG VITE_API_BASE_URL=/api
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/index.html frontend/vite.config.js ./
COPY frontend/public ./public
COPY frontend/src ./src

RUN npm run build

# Stage 2: Unprivileged Nginx serving static assets & reverse-proxying backend API
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime

COPY --chown=101:101 frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder --chown=101:101 /build/dist /usr/share/nginx/html

USER 101

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/healthz >/dev/null || exit 1

CMD ["nginx", "-g", "daemon off;"]
