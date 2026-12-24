import tempfile
import unittest
from fastapi.testclient import TestClient
from neurostack.api import create_app
from neurostack.grounding import select_evidence, validated_quote
from neurostack.runtime import HashEmbedder


class CitationOnly:
    name="citation-only-test"
    supports_batch=False
    def stream(self, prompt, max_tokens, cancel, context=None):
        yield "[source 1]", 0


class GroundingTests(unittest.TestCase):
    def test_adjacent_evidence_and_rank_mapping(self):
        sources=[{"title":"Orchid certificate revocation","text":"The Orchid certificate revocation ticket is OR-88."},
                 {"title":"Orchid certificate renewal","text":"The renewal reference is RN-22. Operators renew Orchid certificates using this reference."}]
        e=select_evidence("What is the Orchid certificate renewal reference?",sources)
        self.assertIsNotNone(e)
        self.assertEqual(e.rank,2)
        self.assertIn("RN-22",e.text)
        self.assertIsNone(validated_quote("[source 1]",e))
        self.assertIsNone(validated_quote("Made-up value [source 1]",e))
        self.assertEqual(validated_quote("RN-22 [source 1]",e),"RN-22 [source 2]")

    def test_missing_entity_and_unrelated_attribute(self):
        sources=[{"title":"Orchid inventory","text":"Orchid inventory is stored in building D. The inventory manager is responsible for stock."}]
        self.assertIsNone(select_evidence("Where is the Maple inventory stored?",sources))
        self.assertIsNone(select_evidence("What is the Orchid administrator password?",sources))

    def test_grounded_api_fallback_abstention_and_stream(self):
        with tempfile.TemporaryDirectory() as root:
            with TestClient(create_app(root,CitationOnly,HashEmbedder,workers=1)) as client:
                r=client.post("/v1/documents/ingest",json={"title":"Harbor pickup location","text":"Harbor parcel pickup location is Bay 7."})
                self.assertEqual(r.status_code,200)
                body={"prompt":"What is the Harbor parcel pickup location?","top_k":1}
                r=client.post("/v1/rag/query",json=body).json()
                self.assertEqual(r["answer_status"],"evidence_fallback")
                self.assertIn("Bay 7",r["text"])
                self.assertIn("[source 1]",r["text"])
                r=client.post("/v1/rag/query",json={"prompt":"What is the Harbor administrator password?"}).json()
                self.assertEqual(r["answer_status"],"abstained")
                self.assertIn("UNKNOWN",r["text"])
                r=client.post("/v1/rag/query",json=dict(body,stream=True))
                self.assertEqual(r.status_code,200)
                self.assertIn("Bay 7",r.text)
                self.assertIn("event: done",r.text)
                r=client.post("/v1/rag/query",json=dict(body,answer_mode="legacy")).json()
                self.assertEqual(r["text"],"[source 1]")

    def test_evidence_only_never_invokes_runtime(self):
        calls=[]
        class NeverGenerate:
            name="must-not-generate"
            supports_batch=False
            def stream(self,*args,**kwargs):
                calls.append("generation")
                raise AssertionError("Evidence mode invoked model")
                yield "",0
        with tempfile.TemporaryDirectory() as root:
            with TestClient(create_app(root,NeverGenerate,HashEmbedder,workers=1)) as client:
                self.assertEqual(client.post("/v1/documents/ingest",json={
                    "title":"Maple tool inventory",
                    "text":"The Maple tool inventory location is cabinet K-41."
                }).status_code,200)
                payload={"prompt":"What is the Maple tool inventory location?",
                         "answer_mode":"evidence","top_k":1}
                result=client.post("/v1/rag/query",json=payload).json()
                self.assertEqual(result["answer_status"],"evidence_only")
                self.assertIsNone(result["model"])
                self.assertFalse(result["generation_used"])
                self.assertIn("K-41",result["text"])
                result=client.post("/v1/rag/query",json={
                    **payload,"prompt":"What is the Maple administrator password?"
                }).json()
                self.assertEqual(result["answer_status"],"abstained")
                result=client.post("/v1/rag/query",json={**payload,"stream":True})
                self.assertIn("K-41",result.text)
                self.assertIn("evidence_only",result.text)
                self.assertEqual(calls,[])


if __name__=="__main__":
    unittest.main()
