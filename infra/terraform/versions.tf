terraform {
  required_version = ">= 1.5"

  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0"
    }
  }

  # Local state, kept outside the Jenkins workspace so it survives workspace clean-ups:
  #   terraform init -backend-config="path=$HOME/.parkwise/terraform.tfstate"
  backend "local" {}
}

provider "docker" {
  host = var.docker_host
}
