ARG NGINX_IMAGE=nginx:alpine
FROM ${NGINX_IMAGE}
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html app.mjs yolo.mjs segmentation.mjs lite.mjs lite-config.mjs /usr/share/nginx/html/
COPY models/ /usr/share/nginx/html/models/
COPY vendor/ /usr/share/nginx/html/vendor/
EXPOSE 80
