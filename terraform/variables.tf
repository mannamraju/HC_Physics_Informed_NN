# Terraform variables file for Azure infrastructure

variable "project_name" {
  description = "Name of the project"
  type        = string
  default     = "seizure-prediction"
  
  validation {
    condition     = can(regex("^[a-z0-9-]{3,20}$", var.project_name))
    error_message = "Project name must be 3-20 characters, lowercase letters, numbers, and hyphens only."
  }
}

variable "environment" {
  description = "Environment (dev, staging, prod)"
  type        = string
  default     = "dev"
  
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, prod."
  }
}

variable "location" {
  description = "Azure location"
  type        = string
  default     = "East US"
}

variable "gpu_vm_size" {
  description = "GPU VM size for ML training"
  type        = string
  default     = "Standard_NC4as_T4_v3"
  
  validation {
    condition = contains([
      "Standard_NC4as_T4_v3",
      "Standard_NC6s_v3",
      "Standard_NC12s_v3",
      "Standard_NC24s_v3"
    ], var.gpu_vm_size)
    error_message = "GPU VM size must be a supported Azure GPU SKU."
  }
}

variable "ml_compute_min_nodes" {
  description = "Minimum number of nodes in ML compute cluster"
  type        = number
  default     = 0
  
  validation {
    condition     = var.ml_compute_min_nodes >= 0 && var.ml_compute_min_nodes <= 10
    error_message = "Minimum nodes must be between 0 and 10."
  }
}

variable "ml_compute_max_nodes" {
  description = "Maximum number of nodes in ML compute cluster"
  type        = number
  default     = 4
  
  validation {
    condition     = var.ml_compute_max_nodes >= 1 && var.ml_compute_max_nodes <= 100
    error_message = "Maximum nodes must be between 1 and 100."
  }
}

variable "app_service_sku" {
  description = "App Service Plan SKU"
  type        = string
  default     = "P1v3"
  
  validation {
    condition = contains([
      "B1", "B2", "B3",
      "S1", "S2", "S3",
      "P1v3", "P2v3", "P3v3"
    ], var.app_service_sku)
    error_message = "App Service SKU must be a valid Azure App Service Plan SKU."
  }
}

variable "storage_replication_type" {
  description = "Storage account replication type"
  type        = string
  default     = "LRS"
  
  validation {
    condition     = contains(["LRS", "GRS", "RAGRS", "ZRS"], var.storage_replication_type)
    error_message = "Storage replication type must be one of: LRS, GRS, RAGRS, ZRS."
  }
}

variable "key_vault_sku" {
  description = "Key Vault SKU"
  type        = string
  default     = "standard"
  
  validation {
    condition     = contains(["standard", "premium"], var.key_vault_sku)
    error_message = "Key Vault SKU must be either 'standard' or 'premium'."
  }
}

variable "enable_private_endpoints" {
  description = "Enable private endpoints for secure connectivity"
  type        = bool
  default     = true
}

variable "allowed_ip_addresses" {
  description = "List of IP addresses allowed to access resources"
  type        = list(string)
  default     = []
}

variable "tags" {
  description = "Additional tags to apply to all resources"
  type        = map(string)
  default     = {}
}
