output "api_url" {
  value = "http://localhost:${var.api_port}"
}

output "ui_url" {
  value = "http://localhost:${var.ui_port}"
}

output "api_docs_url" {
  value = "http://localhost:${var.api_port}/docs"
}

output "weaviate_url" {
  value = "http://localhost:${var.weaviate_http_port}"
}

output "deployed_image_tag" {
  value = var.image_tag
}

output "admin_page_url" {
  value = "http://localhost:${var.ui_port}/Administrator"
}

output "admin_mailbox_url" {
  value = "http://localhost:${var.mailpit_ui_port}"
}
