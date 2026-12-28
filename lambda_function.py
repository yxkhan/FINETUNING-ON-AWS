import json, os, time, boto3   # Import required libraries: json, OS variables, time, and AWS SDK (boto3)

# Create a SageMaker Runtime client to invoke deployed endpoints
runtime = boto3.client("sagemaker-runtime")

# Connect to DynamoDB and select the table whose name is stored in the environment variable LOG_TABLE
dynamo = boto3.resource("dynamodb").Table(os.environ["LOG_TABLE"])

# Read the SageMaker endpoint name from environment variables
ENDPOINT = os.environ["SAGEMAKER_ENDPOINT"]


def safe_json(value):
    """Safely convert any object to JSON string; fallback to str() if conversion fails."""
    try:
        return json.dumps(value)
    except:
        return str(value)


def _parse_body(event):
    """
    Parse the incoming Lambda event and safely extract the body.
    
    Supports two types of input formats:
    1. API Gateway Proxy: {"body": "{ \"inputs\": \"text\" }"}
    2. Direct Lambda Invoke: {"inputs": "text"}
    """
    
    # Case 1: Event contains a "body" key (API Gateway)
    if "body" in event:
        raw = event["body"]

        # If "body" is a JSON string → try decoding it
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}  # Return empty if parsing fails

        # If "body" is already a dict → return as is
        elif isinstance(raw, dict):
            return raw

        else:
            return {}

    # Case 2: Direct invoke (inputs directly inside event)
    else:
        return event if isinstance(event, dict) else {}


def lambda_handler(event, context):
    # Parse input properly whether from API Gateway or direct call
    body = _parse_body(event)

    # Extract the "inputs" field (prompt text)
    text = body.get("inputs", "")

    # Validation: if prompt is empty → return 400 Bad Request
    if not text.strip():
        return {
            "statusCode": 400,
            "body": json.dumps({
                "error": "Empty 'inputs' received by Lambda",
                "raw_event_sample": str(event)[:500]  # Provide event snippet for debugging
            })
        }

    # Payload sent to the SageMaker endpoint for inference
    payload = {
        "inputs": text,
        "parameters": {
            "max_new_tokens": 128,
            "max_length": 256,
            "temperature": 0.0,  # deterministic output
            "top_p": 0.9
        }
    }

    # Invoke the deployed SageMaker model endpoint
    resp = runtime.invoke_endpoint(
        EndpointName=ENDPOINT,
        ContentType="application/json",
        Body=json.dumps(payload),
    )

    # Decode the model prediction result (JSON → Python dict)
    result = json.loads(resp["Body"].read().decode())

    # Prepare log entry for DynamoDB
    log_item = {
        "id": f"{int(time.time()*1000)}#{context.aws_request_id}",  # unique ID
        "prompt": text,                                   # user question
        "response": safe_json(result),                    # model response
        "timestamp": str(int(time.time()))                # timestamp
    }

    # Insert the log into DynamoDB table
    dynamo.put_item(Item=log_item)

    # Return success response to API Gateway/Lambda caller
    return {
        "statusCode": 200,
        "body": json.dumps({"result": result})
    }
