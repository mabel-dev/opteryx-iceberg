"""Read-only Apache Iceberg backend for opteryx-catalog (Tier 1).

Lets a workspace be registered against an external Iceberg catalog (REST; or
SQL, Hive and Glue through pyiceberg, an optional install) instead of the
native Firestore+GCS backend, via the existing
`opteryx.connectors.register_workspace(prefix, OpteryxConnector,
catalog=IcebergMetastore, workspace=..., **properties)` seam. Optional add-on,
kept out of opteryx-catalog/opteryx-core's dependency tree - see the package
README for why.
"""

from .dataset import IcebergDataset
from .fileio import IcebergFileIO
from .fileio import NoFileCredential
from .fileio import NoGoogleAccount
from .metastore import IcebergMetastore
from .metastore import UnrestrictedIcebergMetastore
from .metastore import check_tenant_properties

__all__ = [
    "IcebergDataset",
    "IcebergFileIO",
    "IcebergMetastore",
    "NoFileCredential",
    "NoGoogleAccount",
    "UnrestrictedIcebergMetastore",
    "check_tenant_properties",
]
