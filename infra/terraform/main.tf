# ParkWise (Stage 1 + Stage 2) on the laptop's Docker engine.
# Ollama and Jenkins run natively on macOS (Ollama needs the Apple GPU / native CPU; Jenkins
# drives docker + terraform). Everything else is declared here.

locals {
  labels = {
    "project"    = "parkwise"
    "managed-by" = "terraform"
  }
}

resource "docker_network" "parkwise" {
  name = "parkwise-net"
}

resource "docker_volume" "weaviate_data" {
  name = "parkwise-weaviate-data"
}

resource "docker_volume" "app_state" {
  name = "parkwise-app-state" # SQLite database (dynamic data + reservations)
}

# ---------------------------------------------------------------- Weaviate
resource "docker_image" "weaviate" {
  name         = "cr.weaviate.io/semitechnologies/weaviate:${var.weaviate_version}"
  keep_locally = true
}

resource "docker_container" "weaviate" {
  name    = "parkwise-weaviate"
  image   = docker_image.weaviate.image_id
  restart = "unless-stopped"
  command = ["--host", "0.0.0.0", "--port", "8080", "--scheme", "http"]

  env = [
    "QUERY_DEFAULTS_LIMIT=25",
    "AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true", # bound to localhost only, see ports below
    "PERSISTENCE_DATA_PATH=/var/lib/weaviate",
    "DEFAULT_VECTORIZER_MODULE=none", # vectors come from our own embedding model
    "ENABLE_MODULES=",
    "CLUSTER_HOSTNAME=node1",
  ]

  ports {
    internal = 8080
    external = var.weaviate_http_port
    ip       = "127.0.0.1"
  }
  ports {
    internal = 50051
    external = var.weaviate_grpc_port
    ip       = "127.0.0.1"
  }

  volumes {
    volume_name    = docker_volume.weaviate_data.name
    container_path = "/var/lib/weaviate"
  }

  networks_advanced {
    name    = docker_network.parkwise.name
    aliases = ["weaviate"]
  }

  dynamic "labels" {
    for_each = local.labels
    content {
      label = labels.key
      value = labels.value
    }
  }
}

# ------------------------------------------- Mailpit (Stage 2: administrator's mailbox)
# Catches every e-mail the admin agent sends; the administrator reads them at http://localhost:8025.
resource "docker_image" "mailpit" {
  name         = "axllent/mailpit:${var.mailpit_version}"
  keep_locally = true
}

resource "docker_container" "mailpit" {
  name    = "parkwise-mailpit"
  image   = docker_image.mailpit.image_id
  restart = "unless-stopped"
  env     = ["MP_MAX_MESSAGES=500"]

  ports {
    internal = 8025
    external = var.mailpit_ui_port
    ip       = "127.0.0.1"
  }

  networks_advanced {
    name    = docker_network.parkwise.name
    aliases = ["mailpit"] # SMTP on mailpit:1025, inside the Docker network only
  }

  dynamic "labels" {
    for_each = local.labels
    content {
      label = labels.key
      value = labels.value
    }
  }
}

# -------------------------------------------------------------- FastAPI app
resource "docker_container" "api" {
  name    = "parkwise-api"
  image   = "parkwise-api:${var.image_tag}" # built locally by the pipeline
  restart = "unless-stopped"

  env = [
    "LLM_PROVIDER=${var.llm_provider}",
    "OLLAMA_BASE_URL=${var.ollama_base_url}",
    "OLLAMA_MODEL=${var.ollama_model}",
    "OLLAMA_CPU_ONLY=${var.ollama_cpu_only}",
    "GEMINI_MODEL=${var.gemini_model}",
    "GOOGLE_API_KEY=${var.google_api_key}",
    "OPENAI_MODEL=${var.openai_model}",
    "OPENAI_API_KEY=${var.openai_api_key}",
    "EMBEDDINGS_PROVIDER=${var.embeddings_provider}",
    "VECTOR_BACKEND=weaviate",
    "WEAVIATE_HOST=weaviate",
    "WEAVIATE_HTTP_PORT=8080",
    "WEAVIATE_GRPC_PORT=50051",
    "ADMIN_TOKEN=${var.admin_token}",
    "PUBLIC_BASE_URL=http://localhost:${var.api_port}",
    "AUTO_INGEST=true",
    "SMTP_HOST=mailpit",
    "SMTP_PORT=1025",
    "ADMIN_EMAIL=${var.admin_email}",
    "APPROVAL_TIMEOUT_MIN=${var.approval_timeout_min}",
  ]

  ports {
    internal = 8000
    external = var.api_port
    ip       = "127.0.0.1"
  }

  volumes {
    volume_name    = docker_volume.app_state.name
    container_path = "/app/state"
  }

  networks_advanced {
    name    = docker_network.parkwise.name
    aliases = ["api"]
  }

  # Ollama runs on the Mac. Rancher Desktop resolves host.docker.internal to the Mac by itself;
  # do NOT map it to "host-gateway" here: on Rancher Desktop that points to the Linux VM, not the Mac.

  dynamic "labels" {
    for_each = local.labels
    content {
      label = labels.key
      value = labels.value
    }
  }

  depends_on = [docker_container.weaviate, docker_container.mailpit]
}

# ------------------------------------------------------------- Streamlit UI
resource "docker_container" "ui" {
  name    = "parkwise-ui"
  image   = "parkwise-ui:${var.image_tag}"
  restart = "unless-stopped"
  env     = ["API_URL=http://api:8000", "MAILPIT_URL=http://localhost:${var.mailpit_ui_port}"]

  ports {
    internal = 8501
    external = var.ui_port
    ip       = "127.0.0.1"
  }

  networks_advanced {
    name = docker_network.parkwise.name
  }

  dynamic "labels" {
    for_each = local.labels
    content {
      label = labels.key
      value = labels.value
    }
  }

  depends_on = [docker_container.api]
}
