variable "docker_host" {
  description = "Docker daemon socket. Rancher Desktop with administrative access: unix:///var/run/docker.sock; without it: unix:///Users/<you>/.rd/docker.sock"
  type        = string
  default     = "unix:///var/run/docker.sock"
}

variable "image_tag" {
  description = "Tag of the parkwise-api and parkwise-ui images built by the CI pipeline (git short SHA)"
  type        = string
  default     = "dev"
}

variable "weaviate_version" {
  description = "Weaviate server image version"
  type        = string
  default     = "1.32.0"
}

variable "llm_provider" {
  description = "Default LLM: ollama (local CPU model), gemini or openai"
  type        = string
  default     = "ollama"
  validation {
    condition     = contains(["ollama", "gemini", "openai"], var.llm_provider)
    error_message = "llm_provider must be 'ollama', 'gemini' or 'openai'."
  }
}

variable "ollama_base_url" {
  description = "Ollama runs natively on the Mac (Metal/CPU); containers reach it through host.docker.internal"
  type        = string
  default     = "http://host.docker.internal:11434"
}

variable "ollama_model" {
  type    = string
  default = "qwen2.5:3b"
}

variable "ollama_cpu_only" {
  type    = bool
  default = true
}

variable "gemini_model" {
  type    = string
  default = "gemini-3.8-flash"
}

variable "google_api_key" {
  description = "Gemini API key (pass via TF_VAR_google_api_key; never commit it)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "openai_model" {
  type    = string
  default = "gpt-4.1-mini"
}

variable "openai_api_key" {
  description = "OpenAI API key (pass via TF_VAR_openai_api_key; never commit it)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "admin_token" {
  description = "Token for POST /admin/ingest (pass via TF_VAR_admin_token)"
  type        = string
  default     = "change-me"
  sensitive   = true
}

variable "embeddings_provider" {
  type    = string
  default = "ollama"
}

variable "api_port" {
  type    = number
  default = 8000
}

variable "ui_port" {
  type    = number
  default = 8501
}

variable "weaviate_http_port" {
  type    = number
  default = 8080
}

variable "weaviate_grpc_port" {
  type    = number
  default = 50051
}

# ---------------------------------------------------- Stage 2: administrator approval
variable "mailpit_version" {
  description = "Mailpit image (local SMTP server that catches the administrator's e-mails)"
  type        = string
  default     = "v1.31.6"
}

variable "mailpit_ui_port" {
  description = "Mailpit web UI (the administrator's mailbox) on localhost"
  type        = number
  default     = 8025
}

variable "admin_email" {
  description = "Where approval requests are sent"
  type        = string
  default     = "admin@parkwise.local"
}

variable "approval_timeout_min" {
  description = "Minutes before an unanswered approval request expires and its place is released"
  type        = number
  default     = 240
}
