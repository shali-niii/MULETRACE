from backend.app.investigation.flow_tracer import FlowTracer


def validate_forward(paths):
    errors = []

    for path_num, result in enumerate(paths, start=1):
        accounts = result["Path"]
        transactions = result["Transactions"]

        # Path length validation
        if len(accounts) != len(transactions) + 1:
            errors.append(f"Forward path {path_num}: Invalid path length")

        # No repeated accounts
        if len(accounts) != len(set(accounts)):
            errors.append(f"Forward path {path_num}: Repeated account")

        for i, tx in enumerate(transactions):

            # Check transaction direction
            if tx["From"] != accounts[i]:
                errors.append(f"Forward path {path_num}: Incorrect source account")

            if tx["To"] != accounts[i + 1]:
                errors.append(f"Forward path {path_num}: Incorrect target account")

            # Check chronological order
            if i > 0:
                previous_time = transactions[i - 1]["Time"]
                current_time = tx["Time"]

                if current_time < previous_time:
                    errors.append(f"Forward path {path_num}: Chronology violation")

    return errors


def validate_backward(paths):
    errors = []

    for path_num, result in enumerate(paths, start=1):
        accounts = result["Path"]
        transactions = result["Transactions"]

        # Path length validation
        if len(accounts) != len(transactions) + 1:
            errors.append(f"Backward path {path_num}: Invalid path length")

        # No repeated accounts
        if len(accounts) != len(set(accounts)):
            errors.append(f"Backward path {path_num}: Repeated account")

        for i, tx in enumerate(transactions):

            # Backward traversal reverses the account path,
            # but transaction direction remains unchanged.
            if tx["From"] != accounts[i + 1]:
                errors.append(f"Backward path {path_num}: Incorrect source account")

            if tx["To"] != accounts[i]:
                errors.append(f"Backward path {path_num}: Incorrect target account")

            # Check reverse chronological order
            if i > 0:
                previous_time = transactions[i - 1]["Time"]
                current_time = tx["Time"]

                if current_time > previous_time:
                    errors.append(f"Backward path {path_num}: Chronology violation")

    return errors


def main():
    tracer = FlowTracer()

    account_id = "2052"
    max_hops = 3

    print("\n========== FORWARD FLOW VALIDATION ==========")

    forward_paths, forward_truncated = tracer.trace_forward(
        account_id,
        max_hops=max_hops
    )

    forward_errors = validate_forward(forward_paths)

    print("Paths checked:", len(forward_paths))
    print("Validation errors:", len(forward_errors))

    for error in forward_errors:
        print("ERROR:", error)

    print("\n========== BACKWARD FLOW VALIDATION ==========")

    backward_paths, backward_truncated = tracer.trace_backward(
        account_id,
        max_hops=max_hops
    )

    backward_errors = validate_backward(backward_paths)

    print("Paths checked:", len(backward_paths))
    print("Validation errors:", len(backward_errors))

    for error in backward_errors:
        print("ERROR:", error)

    print("\n========== FINAL RESULT ==========")

    if not forward_errors and not backward_errors:
        print("ALL FLOW TRACER VALIDATION CHECKS PASSED!")
    else:
        print("VALIDATION FAILED. Review the errors above.")

    if forward_truncated or backward_truncated:
        print("WARNING: Path limit reached. Validation may be incomplete.")


if __name__ == "__main__":
    main()