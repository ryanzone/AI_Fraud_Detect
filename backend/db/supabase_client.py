import os
from supabase import create_client, Client
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv()

class SupabaseDB:
    def __init__(self):
        """
        Initializes the Supabase client.
        Requires SUPABASE_URL and SUPABASE_KEY in the .env file.
        """
        self.url = os.getenv("SUPABASE_URL")
        self.key = os.getenv("SUPABASE_KEY")
        
        if not self.url or not self.key:
            print("Error: SUPABASE_URL or SUPABASE_KEY is missing in .env")
            self.client = None
        else:
            print(f"Connecting to Supabase at: {self.url}")
            self.client: Client = create_client(self.url, self.key)
            print("Supabase connected successfully!")

    def insert_upi_transaction(self, data):
        """
        Inserts a UPI transaction record.
        'data' should be a dict matching the 'upi_transactions' table columns.
        """
        if not self.client: return None
        
        response = self.client.table("upi_transactions").insert(data).execute()
        return response.data

    def insert_media_metadata(self, data):
        """
        Inserts deepfake/document metadata.
        'data' should be a dict matching the 'media_metadata' table columns.
        """
        if not self.client: return None
        
        response = self.client.table("media_metadata").insert(data).execute()
        return response.data

    def search_similar_fraud(self, embedding_vector, match_threshold=0.5, match_count=5):
        """
        Searches for similar fraud patterns using pgvector via an RPC function in Supabase.
        The RPC function 'match_fraud_patterns' must be defined in Supabase.
        """
        if not self.client: return None
        
        # This calls a PostgreSQL function registered in Supabase
        # SELECT * FROM match_fraud_patterns(embedding_vector, match_threshold, match_count)
        rpc_params = {
            "query_embedding": embedding_vector,
            "match_threshold": match_threshold,
            "match_count": match_count
        }
        
        response = self.client.rpc("match_fraud_patterns", rpc_params).execute()
        return response.data

    def get_user_risk_history(self, upi_id):
        """
        Retrieves all past transactions and analysis for a specific UPI ID.
        """
        if not self.client: return None
        
        response = self.client.table("upi_transactions").select("*").eq("upi_id", upi_id).execute()
        return response.data

if __name__ == "__main__":
    # Test connection
    db = SupabaseDB()
    if db.client:
        print("Test Complete.")
