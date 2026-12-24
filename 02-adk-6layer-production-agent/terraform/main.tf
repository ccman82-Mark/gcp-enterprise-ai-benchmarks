terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0.0"
    }
  }
}

variable "project_id" {
  description = "Target Google Cloud project ID (do not hardcode project IDs in source)"
  type        = string
}

variable "region" {
  description = "Primary deployment region"
  type        = string
  default     = "asia-northeast3"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_service_account" "adk_agent_sa" {
  account_id   = "adk-prod-agent-sa"
  display_name = "Least-Privilege 6-Layer ADK Production Agent SA"
}

resource "google_project_iam_member" "adk_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.adk_agent_sa.email}"
}

resource "google_project_iam_member" "adk_trace_agent" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.adk_agent_sa.email}"
}
